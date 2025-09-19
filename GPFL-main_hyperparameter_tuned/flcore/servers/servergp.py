import copy
import torch
import torch.nn as nn
import numpy as np
import time
from collections import OrderedDict
from flcore.trainmodel.models import GlobalPrototype  # Assumes GlobalPrototype is defined in your models.py
from flcore.trainmodel.models import LocalModel         # Make sure LocalModel is imported!
from flcore.trainmodel.models import GCE, CoV, LocalModel, GlobalPrototype
from flcore.clients.clientgp import clientGP

class GPFL:
    def __init__(self, args, times):
        self.args = args
        self.times = times
        self.device = args.device
        self.dataset = args.dataset
        self.global_rounds = args.global_rounds
        self.global_model = copy.deepcopy(args.model)
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.join_clients = int(self.num_clients * self.join_ratio)
        self.clients = []
        self.selected_clients = []
        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []
        self.rs_test_acc = []
        self.rs_train_loss = []
        self.eval_gap = args.eval_gap
        self.Budget = []

        # Get feature dimension from the head (as you set in main)
        self.feature_dim = list(args.model.head.parameters())[0].shape[1]

        # Create or use provided GCE and CoV modules.
        if not hasattr(self.args, 'GCE') or self.args.GCE is None:
            from flcore.trainmodel.models import GCE
            self.args.GCE = GCE(in_features=self.feature_dim, num_classes=self.args.num_classes, dev=self.args.device).to(self.args.device)

        if not hasattr(self.args, 'CoV') or self.args.CoV is None:
            from flcore.trainmodel.models import CoV
            self.args.CoV = CoV(self.feature_dim).to(self.args.device)

        self.set_clients(self.args, clientGP)
        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

    def set_clients(self, args, clientObj):
        from utils.data_utils import read_client_data  # if needed here
        for i in range(self.num_clients):
            train_data = read_client_data(self.dataset, i, is_train=True)
            test_data = read_client_data(self.dataset, i, is_train=False)
            client = clientObj(args, 
                               id=i, 
                               train_samples=len(train_data), 
                               test_samples=len(test_data))
            self.clients.append(client)

    def select_clients(self):
        if self.random_join_ratio:
            join_clients = np.random.choice(range(self.join_clients, self.num_clients+1), 1, replace=False)[0]
        else:
            join_clients = self.join_clients
        selected_clients = list(np.random.choice(self.clients, join_clients, replace=False))
        return selected_clients

    def send_models(self):
        assert (len(self.clients) > 0)
        for client in self.clients:
            client.set_parameters(self.global_model)

    def add_parameters(self, w, client_model):
        # Here, we add parameters using a weighted sum.
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            server_param.data += client_param.data.clone() * w

    def aggregate_parameters(self, ema_decay=0.9):
        """
        Update only the feature extractor parameters using an EMA update.
        This avoids key mismatches since the uploaded models are just feature extractors.
        """
        assert (len(self.uploaded_models) > 0)
        # Get the global feature extractor's state dict
        global_state = self.global_model.feature_extractor.state_dict()

        # Iterate through each uploaded client model (feature extractor)
        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            client_state = client_model.state_dict()  # These keys should match the ones in global_state
            for key in global_state.keys():
                # EMA update: new_param = ema_decay*global_param + (1-ema_decay)*client_param
                global_state[key] = ema_decay * global_state[key] + (1 - ema_decay) * client_state[key]

        # Load the updated state dict into the global feature extractor
        self.global_model.feature_extractor.load_state_dict(global_state)

    def test_metrics(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.clients:
            ct, ns, auc = c.test_metrics()
            print(f'Client {c.id}: Acc: {ct*1.0/ns}, AUC: {auc}')
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)
        ids = [c.id for c in self.clients]
        return ids, num_samples, tot_correct, tot_auc

    def train_metrics(self):
        num_samples = []
        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            print(f'Client {c.id}: Train loss: {cl*1.0/ns}')
            num_samples.append(ns)
            losses.append(cl*1.0)
        ids = [c.id for c in self.clients]
        return ids, num_samples, losses

    def evaluate(self, acc=None, loss=None):
        stats = self.test_metrics()
        stats_train = self.train_metrics()
        test_acc = sum(stats[2])*1.0 / sum(stats[1])
        test_auc = sum(stats[3])*1.0 / sum(stats[1])
        train_loss = sum(stats_train[2])*1.0 / sum(stats_train[1])
        accs = [a / n for a, n in zip(stats[2], stats[1])]
        aucs = [a / n for a, n in zip(stats[3], stats[1])]
        if acc is None:
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(test_acc)
        if loss is None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)
        print("Averaged Train Loss: {:.4f}".format(train_loss))
        print("Averaged Test Accurancy: {:.4f}".format(test_acc))
        print("Averaged Test AUC: {:.4f}".format(test_auc))
        print("Std Test Accurancy: {:.4f}".format(np.std(accs)))
        print("Std Test AUC: {:.4f}".format(np.std(aucs)))

    def train(self):
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate performance")
                self.evaluate()
            # Each selected client performs local training
            for client in self.selected_clients:
                client.train()
            self.receive_models()
            self.aggregate_parameters()  # now using EMA update
            self.send_models()
            self.global_GCE()
            self.global_CoV()
            self.Budget.append(time.time() - s_t)
            print('-'*50, self.Budget[-1])
        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print(sum(self.Budget[1:]) / len(self.Budget[1:]))

    def receive_models(self):
        assert (len(self.selected_clients) > 0)
        active_train_samples = 0
        for client in self.selected_clients:
            active_train_samples += client.train_samples
        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []
        for client in self.selected_clients:
            self.uploaded_weights.append(client.train_samples / active_train_samples)
            self.uploaded_ids.append(client.id)
            # Note: we assume you want to aggregate feature extractors only.
            self.uploaded_models.append(client.model.feature_extractor)
            
    def global_GCE(self):
        active_train_samples = 0
        for client in self.selected_clients:
            active_train_samples += client.train_samples
        self.uploaded_weights = []
        self.uploaded_model_gs = []
        for client in self.selected_clients:
            self.uploaded_weights.append(client.train_samples / active_train_samples)
            self.uploaded_model_gs.append(client.GCE)
        self.GCE = copy.deepcopy(self.uploaded_model_gs[0])
        for param in self.GCE.parameters():
            param.data = torch.zeros_like(param.data)
        for w, client_model in zip(self.uploaded_weights, self.uploaded_model_gs):
            self.add_GCE(w, client_model)
        for client in self.clients:
            client.set_GCE(self.GCE)

    def add_GCE(self, w, GCE):
        for server_param, client_param in zip(self.GCE.parameters(), GCE.parameters()):
            server_param.data += client_param.data.clone() * w
            
    def global_CoV(self):
        active_train_samples = 0
        for client in self.selected_clients:
            active_train_samples += client.train_samples
        self.uploaded_weights = []
        self.uploaded_model_gs = []
        for client in self.selected_clients:
            self.uploaded_weights.append(client.train_samples / active_train_samples)
            self.uploaded_model_gs.append(client.CoV)
        self.CoV = copy.deepcopy(self.uploaded_model_gs[0])
        for param in self.CoV.parameters():
            param.data = torch.zeros_like(param.data)
        for w, client_model in zip(self.uploaded_weights, self.uploaded_model_gs):
            self.add_CoV(w, client_model)
        for client in self.clients:
            client.set_CoV(self.CoV)

    def add_CoV(self, w, CoV):
        for server_param, client_param in zip(self.CoV.parameters(), CoV.parameters()):
            server_param.data += client_param.data.clone() * w

