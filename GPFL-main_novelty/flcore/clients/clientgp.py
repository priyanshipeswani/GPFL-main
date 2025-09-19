import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from sklearn.preprocessing import label_binarize
from sklearn import metrics
from utils.data_utils import read_client_data
from flcore.trainmodel.models import LocalModel 

class clientGP:
    def __init__(self, args, id, train_samples, test_samples):
        self.model = copy.deepcopy(args.model)
        self.dataset = args.dataset
        self.device = args.device
        self.id = id

        self.num_classes = args.num_classes
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_steps = args.local_steps

        self.CEloss = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        # Create a Cosine Annealing scheduler for the client optimizer
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.local_steps)

        self.feature_dim = list(self.model.head.parameters())[0].shape[1]

        self.lamda = args.lamda
        self.mu = args.mu

        self.GCE = copy.deepcopy(args.GCE)
        self.GCE_opt = torch.optim.SGD(self.GCE.parameters(), lr=self.learning_rate, weight_decay=self.mu)
        self.GCE_frozen = copy.deepcopy(self.GCE)

        self.CoV = copy.deepcopy(args.CoV)
        self.CoV_opt = torch.optim.SGD(self.CoV.parameters(), lr=self.learning_rate, weight_decay=self.mu)

        self.generic_conditional_input = torch.zeros(self.feature_dim).to(self.device)
        self.personalized_conditional_input = torch.zeros(self.feature_dim).to(self.device)

        trainloader = self.load_train_data()
        self.sample_per_class = torch.zeros(self.num_classes).to(self.device)
        for x, y in trainloader:
            for yy in y:
                self.sample_per_class[yy.item()] += 1
        self.sample_per_class = self.sample_per_class / torch.sum(self.sample_per_class)

    def load_train_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        train_data = read_client_data(self.dataset, self.id, is_train=True)
        return DataLoader(train_data, batch_size, drop_last=True, shuffle=True)

    def load_test_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        test_data = read_client_data(self.dataset, self.id, is_train=False)
        return DataLoader(test_data, batch_size, drop_last=True, shuffle=False)

    def train(self):
        trainloader = self.load_train_data()
        self.model.train()

        for step in range(self.local_steps):
            for _, (x, y) in enumerate(trainloader):
                # Ensure x is moved to the device
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                feat = self.model.feature_extractor(x)

                # Apply CoV with personalized conditional input
                feat_P = self.CoV(feat, self.personalized_conditional_input)
                output = self.model.head(feat_P)

                # Apply CoV with generic conditional input and compute GCE loss
                feat_G = self.CoV(feat, self.generic_conditional_input)
                softmax_loss = self.GCE(feat_G, y)

                loss = self.CEloss(output, y)
                loss += softmax_loss

                # Regularization: align feat_G with frozen GCE embeddings
                emb = torch.zeros_like(feat_G)
                for i, yy in enumerate(y):
                    emb[i, :] = self.GCE_frozen.embedding(yy).detach().squeeze().data

                loss += torch.norm(feat_G - emb, 2) * self.lamda

                # Backpropagate and update parameters
                self.optimizer.zero_grad()
                self.GCE_opt.zero_grad()
                self.CoV_opt.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.GCE_opt.step()
                self.CoV_opt.step()

            # Update the scheduler at the end of each epoch
            self.scheduler.step()

    def set_parameters(self, feature_extractor):
        """
        Set global feature extractor parameters for the client.
        """
        self.global_feature_extractor = feature_extractor
        for new_param, old_param in zip(feature_extractor.parameters(), self.model.feature_extractor.parameters()):
            old_param.data = new_param.data.clone()

    def set_GCE(self, GCE):
        """
        Set global generic conditional embedding (GCE) for the client.
        """
        self.generic_conditional_input = torch.zeros(self.feature_dim).to(self.device)
        self.personalized_conditional_input = torch.zeros(self.feature_dim).to(self.device)

        embeddings = self.GCE.embedding(torch.tensor(range(self.num_classes), device=self.device))
        for l, emb in enumerate(embeddings):
            self.generic_conditional_input.data += emb / self.num_classes
            self.personalized_conditional_input.data += emb * self.sample_per_class[l]

        for new_param, old_param in zip(GCE.parameters(), self.GCE.parameters()):
            old_param.data = new_param.data.clone()

        self.GCE_frozen = copy.deepcopy(self.GCE)

    def set_CoV(self, CoV):
        """
        Set global CoV model parameters for the client.
        """
        for new_param, old_param in zip(CoV.parameters(), self.CoV.parameters()):
            old_param.data = new_param.data.clone()

    def test_metrics(self, model=None):
        """
        Compute test accuracy and AUC score for the client model.
        """
        testloader = self.load_test_data()
        if model is None:
            model = self.model
        model.eval()

        test_acc = 0
        test_num = 0
        y_prob = []
        y_true = []

        with torch.no_grad():
            for x, y in testloader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                feat = self.model.feature_extractor(x)
                feat_P = self.CoV(feat, self.personalized_conditional_input)
                output = self.model.head(feat_P)

                test_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]

                y_prob.append(F.softmax(output, dim=1).detach().cpu().numpy())
                lb = label_binarize(y.detach().cpu().numpy(), classes=np.arange(self.num_classes))
                y_true.append(lb)

        y_prob = np.concatenate(y_prob, axis=0)
        y_true = np.concatenate(y_true, axis=0)

        auc = metrics.roc_auc_score(y_true, y_prob, average='micro')

        return test_acc, test_num, auc

    def train_metrics(self, model=None):
        """
        Compute training loss for the client model.
        """
        trainloader = self.load_train_data()
        if model is None:
            model = self.model
        model.eval()

        train_num = 0
        losses = 0
        with torch.no_grad():
            for x, y in trainloader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                feat = self.model.feature_extractor(x)

                feat_P = self.CoV(feat, self.personalized_conditional_input)
                output = self.model.head(feat_P)

                feat_G = self.CoV(feat, self.generic_conditional_input)
                softmax_loss = self.GCE(feat_G, y)

                loss = self.CEloss(output, y)
                loss += softmax_loss

                emb = torch.zeros_like(feat_G)
                for i, yy in enumerate(y):
                    emb[i, :] = self.GCE_frozen.embedding(yy).detach().squeeze().data
                loss += torch.norm(feat_G - emb, 2) * self.lamda

                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]

        return losses, train_num
        
            
    def send_prototypes(self):
        """
        Compute and return class‐wise feature prototypes (mean of features)
        from the client's entire training set.
        """
        self.model.eval()
        feature_dim = list(self.model.head.parameters())[0].shape[1]

        # Accumulators: sum of feature vectors and count per class
        sum_feats   = {c: torch.zeros(feature_dim)        for c in range(self.num_classes)}
        count_feats = {c: 0                                for c in range(self.num_classes)}

        with torch.no_grad():
            for x, y in self.load_train_data():
                # move inputs to device
                if isinstance(x, list):
                    x = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                feats = self.model.feature_extractor(x)  # [batch_size, feature_dim]

                # accumulate per‐sample
                for feat_vec, lbl in zip(feats, y):
                    c = lbl.item()
                    sum_feats[c]   += feat_vec.detach().cpu()
                    count_feats[c] += 1

        # build the prototype dict: mean = sum / count
        prototypes = {}
        for c in range(self.num_classes):
            if count_feats[c] > 0:
                prototypes[c] = (sum_feats[c] / count_feats[c]).numpy()
        return prototypes



