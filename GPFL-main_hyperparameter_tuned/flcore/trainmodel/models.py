import torch
import torch.nn as nn

# Default batch size if needed (not used in model definitions)
batch_size = 16

class LocalModel(nn.Module):
    def __init__(self, feature_extractor, head):
        super(LocalModel, self).__init__()
        self.feature_extractor = feature_extractor
        self.head = head
        
    def forward(self, x, feat=False):
        out = self.feature_extractor(x)
        if feat:
            return out
        else:
            out = self.head(out)
            return out
        
class HARCNN(nn.Module):
    def __init__(self, in_channels=9, dim_hidden=64*26, num_classes=6, conv_kernel_size=(1, 9), pool_kernel_size=(1, 2)):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=conv_kernel_size),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=pool_kernel_size, stride=2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=conv_kernel_size),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=pool_kernel_size, stride=2)
        )
        self.fc = nn.Sequential(
            nn.Linear(dim_hidden, 1024),
            nn.ReLU(), 
            nn.Linear(1024, 512),
            nn.ReLU(), 
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out
        
class AmazonMLP(nn.Module):
    def __init__(self):
        super(AmazonMLP, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(5000, 1000), 
            nn.ReLU(), 
            nn.Linear(1000, 500), 
            nn.ReLU(),
            nn.Linear(500, 100), 
            nn.ReLU()
        )
        self.fc = nn.Linear(100, 2)

    def forward(self, x):
        out = self.encoder(x)
        out = self.fc(out)
        return out

# FedAvgCNN modified for an optional explicit flattened dimension.
class FedAvgCNN(nn.Module):
    def __init__(self, in_features=1, num_classes=10, input_size=(1,28,28), dim=None, dim1=512):
        """
        Args:
            in_features (int): Number of input channels.
            num_classes (int): Number of output classes.
            input_size (tuple): Size of the input image (channels, height, width).
            dim (int, optional): If provided, this is used as the flattened dimension.
                                 Otherwise, it is computed dynamically.
            dim1 (int): Hidden dimension for the fc1 layer.
        """
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features,
                      32,
                      kernel_size=5,
                      padding=0,
                      stride=1,
                      bias=True),
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(kernel_size=(2,2))
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32,
                      64,
                      kernel_size=5,
                      padding=0,
                      stride=1,
                      bias=True),
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(kernel_size=(2,2))
        )
        self.feature_extractor = nn.Sequential(
            self.conv1,
            self.conv2
        )
        # Choose flattened size based on provided dim or dynamically computed value.
        if dim is None:
            flattened_size = self._get_flattened_size(input_size)
        else:
            flattened_size = dim
            
        self.fc1 = nn.Sequential(
            nn.Linear(flattened_size, dim1), 
            nn.ReLU(inplace=True)
        )
        self.fc = nn.Linear(dim1, num_classes)

    def _get_flattened_size(self, input_size):
        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_size)
            out = self.feature_extractor(dummy_input)
            flattened = torch.flatten(out, 1)
        return flattened.size(1)

    def forward(self, x):
        out = self.feature_extractor(x)
        out = torch.flatten(out, 1)
        out = self.fc1(out)
        out = self.fc(out)
        return out

class fastText(nn.Module):
    def __init__(self, hidden_dim, padding_idx=0, vocab_size=98635, num_classes=10):
        super(fastText, self).__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        text, text_lengths = x
        embedded_sent = self.embedding(text)
        h = self.fc1(embedded_sent.mean(1))
        z = self.fc(h)
        out = z
        return out
        
class GlobalPrototype:
    def __init__(self, num_classes, prototype_dim, device='cuda'):
        """
        Initializes the global prototype with zero vectors for each class.
        
        num_classes: The number of classes in the dataset (e.g., CIFAR-100 has 100 classes).
        prototype_dim: The dimension of each class prototype (output size of feature extractor).
        device: The device to use (default 'cuda').
        """
        self.num_classes = num_classes
        self.prototype_dim = prototype_dim
        self.device = device
        # Initialize global prototypes (one per class)
        self.global_prototypes = torch.zeros(num_classes, prototype_dim).to(self.device)
        
class GCE(nn.Module):
    def __init__(self, in_features, num_classes, dev='cpu'):
        super(GCE, self).__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.embedding = nn.Embedding(num_classes, in_features)
        self.dev = dev

    def forward(self, x, label):
        import torch.nn.functional as F
        embeddings = self.embedding(torch.tensor(range(self.num_classes), device=self.dev))
        cosine = F.linear(F.normalize(x), F.normalize(embeddings))
        one_hot = torch.zeros(cosine.size(), device=self.dev)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        softmax_value = F.log_softmax(cosine, dim=1)
        softmax_loss = one_hot * softmax_value
        softmax_loss = -torch.mean(torch.sum(softmax_loss, dim=1))
        return softmax_loss


class CoV(nn.Module):
    def __init__(self, in_dim):
        super(CoV, self).__init__()
        self.Conditional_gamma = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.LayerNorm([in_dim]),
        )
        self.Conditional_beta = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.LayerNorm([in_dim]),
        )
        self.act = nn.ReLU()

    def forward(self, x, context):
        gamma = self.Conditional_gamma(context)
        beta = self.Conditional_beta(context)
        out = torch.multiply(x, gamma + 1)
        out = torch.add(out, beta)
        out = self.act(out)
        return out



