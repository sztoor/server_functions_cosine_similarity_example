
from fedn.common.log_config import logger
from fedn.network.combiner.hooks.allowed_import import Dict, List, ServerFunctionsBase, Tuple, np

class ServerFunctions(ServerFunctionsBase):
    def __init__(self, similarity_threshold: float = 0.05) -> None:
        self.round = 0
        self.lr = 0.1
        self.similarity_threshold = similarity_threshold

    def client_selection(self, client_ids: List[str]) -> List[str]:
        # Select all active clients that have successfully submitted their local models.
        return client_ids

    def _flatten_params(self, params: List[np.ndarray]) -> np.ndarray:
        """Flatten model parameters into a single 1D vector."""
        return np.concatenate([p.flatten() for p in params])

    def aggregate(
        self,
        previous_global: List[np.ndarray],
        client_updates: Dict[str, Tuple[List[np.ndarray], dict]]
    ) -> List[np.ndarray]:
        """
        Aggregate with:
         - delta-based cosine similarity diagnostics
         - exclusion of suspicious clients
         - weighted FedAvg over remaining clients
        """
        items = list(client_updates.items())  # [(client_id, (params, metadata))]
        client_ids = [cid for cid, _ in items]
        client_params = [params for _, (params, _) in items]
        num_clients = len(client_params)

        if num_clients == 0:
            logger.warning("No clients participated in this round.")
            return previous_global

        # --- Compute deltas (client - previous_global) ---
        prev_flat = self._flatten_params(previous_global)
        flat_deltas, norms = [], []
        for params in client_params:
            flat = self._flatten_params(params)
            delta = flat - prev_flat
            flat_deltas.append(delta)
            norms.append(np.linalg.norm(delta))

        # --- Cosine similarity matrix ---
        similarity_matrix = np.zeros((num_clients, num_clients), dtype=float)
        for i in range(num_clients):
            for j in range(i + 1, num_clients):
                denom = norms[i] * norms[j]
                sim = float(np.dot(flat_deltas[i], flat_deltas[j]) / denom) if denom > 0 else 0.0
                similarity_matrix[i, j] = sim
                similarity_matrix[j, i] = sim

        # --- Average similarity per client ---
        avg_sim = np.zeros(num_clients, dtype=float)
        if num_clients > 1:
            avg_sim = np.sum(similarity_matrix, axis=1) / (num_clients - 1)

        for cid, s in zip(client_ids, avg_sim):
            logger.info(f"Round {self.round}: Avg delta-cosine similarity for {cid}: {s:.4f}")

        # --- Mark suspicious clients ---
        suspicious_indices = [i for i, s in enumerate(avg_sim) if s < self.similarity_threshold]
        suspicious_clients = [client_ids[i] for i in suspicious_indices]

        if suspicious_clients:
            logger.warning(f"Round {self.round}: Excluding suspicious clients: {suspicious_clients}")

        # --- Keep only non-suspicious clients ---
        keep_indices = [i for i in range(num_clients) if i not in suspicious_indices]
        if len(keep_indices) < 3:  # safeguard
            logger.warning("Too many exclusions, falling back to ALL clients.")
            keep_indices = list(range(num_clients))

        kept_client_ids = [client_ids[i] for i in keep_indices]
        logger.info(f"Round {self.round}: Clients used for FedAvg: {kept_client_ids}")

        # === Weighted FedAvg ===
        weighted_sum = [np.zeros_like(param) for param in previous_global]
        total_weight = 0

        for i in keep_indices:
            client_id = client_ids[i]
            client_parameters, metadata = client_updates[client_id]
            num_examples = metadata.get("num_examples", 1)

            total_weight += num_examples
            for j, param in enumerate(client_parameters):
                weighted_sum[j] += param * num_examples

        if total_weight == 0:
            logger.error("Aggregation failed: total_weight = 0.")
            return previous_global

        new_global = [param / total_weight for param in weighted_sum]
        logger.info("Models aggregated with FedAvg + cosine similarity filtering")
        return new_global


