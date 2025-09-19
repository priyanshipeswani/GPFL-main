import copy
import torch
import torch.nn as nn
import numpy as np
import time
from collections import OrderedDict
from flcore.trainmodel.models import GlobalPrototype, LocalModel, GCE, CoV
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

        # Get feature dimension from the head
        self.feature_dim = list(args.model.head.parameters())[0].shape[1]

        # Initialize or use provided GCE and CoV
        if not hasattr(self.args, 'GCE') or self.args.GCE is None:
            self.args.GCE = GCE(in_features=self.feature_dim,
                                 num_classes=self.args.num_classes,
                                 dev=self.args.device).to(self.device)
        if not hasattr(self.args, 'CoV') or self.args.CoV is None:
            self.args.CoV = CoV(self.feature_dim).to(self.device)

        # Create client objects
        self.set_clients(self.args, clientGP)
        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

    def set_clients(self, args, clientObj):
        from utils.data_utils import read_client_data
        for i in range(self.num_clients):
            train_data = read_client_data(self.dataset, i, is_train=True)
            test_data  = read_client_data(self.dataset, i, is_train=False)
            client = clientObj(args,
                               id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data))
            self.clients.append(client)

    # ─────────────── Old random selection (you can still keep it) ───────────────
    def select_clients(self):
        if self.random_join_ratio:
            join_clients = np.random.choice(
                range(self.join_clients, self.num_clients+1), 1, replace=False
            )[0]
        else:
            join_clients = self.join_clients
        return list(np.random.choice(self.clients, join_clients, replace=False))
    # ────────────────────────────────────────────────────────────────────────────

    def send_models(self):
        assert self.clients, "No clients to send to"
        for client in self.clients:
            client.set_parameters(self.global_model)

    def add_parameters(self, w, client_model):
        for server_param, client_param in zip(
            self.global_model.parameters(),
            client_model.parameters()
        ):
            server_param.data += client_param.data.clone() * w

    def aggregate_parameters(self, ema_decay=0.9):
        assert self.uploaded_models, "No models to aggregate"
        global_state = self.global_model.feature_extractor.state_dict()
        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            client_state = client_model.state_dict()
            for key in global_state:
                global_state[key] = (
                    ema_decay * global_state[key]
                    + (1 - ema_decay) * client_state[key]
                )
        self.global_model.feature_extractor.load_state_dict(global_state)

    def test_metrics(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.clients:
            ct, ns, auc = c.test_metrics()
            print(f'Client {c.id}: Acc: {ct/ns:.4f}, AUC: {auc:.4f}')
            num_samples.append(ns)
            tot_correct.append(ct)
            tot_auc.append(auc * ns)
        ids = [c.id for c in self.clients]
        return ids, num_samples, tot_correct, tot_auc

    def train_metrics(self):
        num_samples = []
        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            print(f'Client {c.id}: Train loss: {cl/ns:.4f}')
            num_samples.append(ns)
            losses.append(cl)
        ids = [c.id for c in self.clients]
        return ids, num_samples, losses

    def evaluate(self, acc=None, loss=None):
        stats      = self.test_metrics()
        stats_train= self.train_metrics()
        test_acc   = sum(stats[2]) / sum(stats[1])
        test_auc   = sum(stats[3]) / sum(stats[1])
        train_loss = sum(stats_train[2]) / sum(stats_train[1])
        if acc is None:
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(test_acc)
        if loss is None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)

        print(f"Averaged Train Loss: {train_loss:.4f}")
        print(f"Averaged Test Accuracy: {test_acc:.4f}")
        print(f"Averaged Test AUC: {test_auc:.4f}")
        print(f"Std Test Accuracy: {np.std([c/s for c,s in zip(stats[2], stats[1])]):.4f}")
        print(f"Std Test AUC: {np.std([a/s for a,s in zip(stats[3], stats[1])]):.4f}")

    def train(self, selected_clients=None):
        for i in range(self.global_rounds + 1):
            # ── Select clients at the start of each round
            # Option A: Random sampling
            # self.selected_clients = self.select_clients()
            # Option B: Greedy diversity sampling
            self.selected_clients = self.select_clients_greedy(self.clients)

            s_t = time.time()
            print(f"Selected Clients in Round {i}: {len(self.selected_clients)}")

            if len(self.selected_clients) == 0:
                print("Warning: No clients selected!")

            if i % self.eval_gap == 0:
                print(f"\n-------------Round {i}-------------")
                self.evaluate()

            # Local training on selected clients
            for client in self.selected_clients:
                client.train()
                client.scheduler.step()

            # Receive and aggregate models
            self.receive_models()
            self.aggregate_parameters()
            self.send_models()

            # Update global GCE and CoV modules
            self.global_GCE()
            self.global_CoV()

            # Track and print round time
            self.Budget.append(time.time() - s_t)
            print('-' * 50, f"Round time: {self.Budget[-1]:.2f}s")

        # Final evaluation metrics
        print("\nBest Test Acc:", max(self.rs_test_acc))
        print("Avg Time per Round:", sum(self.Budget[1:]) / len(self.Budget[1:]))




    def receive_models(self):
        assert self.selected_clients, "No clients selected!"
        total_samples = sum(c.train_samples for c in self.selected_clients)
        self.uploaded_weights = []
        self.uploaded_ids     = []
        self.uploaded_models  = []
        for c in self.selected_clients:
            self.uploaded_weights.append(c.train_samples / total_samples)
            self.uploaded_ids.append(c.id)
            self.uploaded_models.append(c.model.feature_extractor)

    def global_GCE(self):
        total_samples = sum(c.train_samples for c in self.selected_clients)
        self.uploaded_weights = []
        self.uploaded_model_gs= []
        for c in self.selected_clients:
            self.uploaded_weights.append(c.train_samples / total_samples)
            self.uploaded_model_gs.append(c.GCE)
        self.GCE = copy.deepcopy(self.uploaded_model_gs[0])
        for p in self.GCE.parameters():
            p.data.zero_()
        for w, model in zip(self.uploaded_weights, self.uploaded_model_gs):
            self.add_GCE(w, model)
        for c in self.clients:
            c.set_GCE(self.GCE)

    def add_GCE(self, w, GCE_model):
        for sp, cp in zip(self.GCE.parameters(), GCE_model.parameters()):
            sp.data += cp.data.clone() * w

    def global_CoV(self):
        total_samples = sum(c.train_samples for c in self.selected_clients)
        self.uploaded_weights = []
        self.uploaded_model_gs= []
        for c in self.selected_clients:
            self.uploaded_weights.append(c.train_samples / total_samples)
            self.uploaded_model_gs.append(c.CoV)
        self.CoV = copy.deepcopy(self.uploaded_model_gs[0])
        for p in self.CoV.parameters():
            p.data.zero_()
        for w, model in zip(self.uploaded_weights, self.uploaded_model_gs):
            self.add_CoV(w, model)
        for c in self.clients:
            c.set_CoV(self.CoV)

    def add_CoV(self, w, CoV_model):
        for sp, cp in zip(self.CoV.parameters(), CoV_model.parameters()):
            sp.data += cp.data.clone() * w

    # ────────────── New helper methods for greedy selection ──────────────

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute cosine similarity between two 1-D numpy arrays.
        """
        denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
        return float(np.dot(a, b) / denom)

    def calculate_diversity_gain(self,
                                 selected_prototypes: dict[int, np.ndarray],
                                 new_prototype:      np.ndarray
                                ) -> float:
        """
        Given already‐selected prototypes (class→vector) and a new vector,
        return sum of (1 − cosine_similarity). Higher ⇒ more diversity.
        """
        gain = 0.0
        for proto in selected_prototypes.values():
            gain += (1.0 - self.cosine_similarity(proto, new_prototype))
        return gain

    def select_clients_greedy(self,
                              clients: list[clientGP],
                              threshold: float = 0.1
                             ) -> list[clientGP]:
        """
        Greedily select clients by prototype diversity gain.
        
        Args:
            clients: List of clientGP objects.
            threshold: Minimum gain to include a new client.
        Returns:
            A variable‐sized list of selected clients.
        """
        # Map each client object → its class‐wise prototypes
        all_prototypes = {c: c.send_prototypes() for c in clients}

        selected_clients   = []
        selected_prototypes= {}  # class → prototype vector

        while True:
            best_client = None
            best_gain   = float('-inf')

            for client, proto_dict in all_prototypes.items():
                if client in selected_clients:
                    continue

                total_gain = 0.0
                # compute marginal gain if we add this client's prototypes
                for cls, vec in proto_dict.items():
                    if cls not in selected_prototypes:
                        # first time seeing this class ⇒ treat as full gain
                        total_gain += 1.0
                    else:
                        total_gain += self.calculate_diversity_gain(
                            selected_prototypes, vec
                        )

                if total_gain > best_gain:
                    best_gain   = total_gain
                    best_client = client

            if best_gain > threshold:
                # Accept this client
                selected_clients.append(best_client)
                # Merge its prototypes into the selected set
                for cls, vec in all_prototypes[best_client].items():
                    selected_prototypes[cls] = vec
            else:
                # No more clients add enough diversity
                break

        return selected_clients

