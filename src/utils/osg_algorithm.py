"""
Scene Segmentation Algorithms

Implements multiple algorithms for grouping shots into scenes:
1. Learnable OSG (blockDivideDSum) - Dynamic programming with learned embeddings
2. OSG-DP - Classic Optimal Sequential Grouping with dynamic programming
3. Spectral Clustering - Graph-based with temporal constraints
"""

import numpy as np
from numpy.linalg import norm
from sklearn.cluster import SpectralClustering


class OptimalSequentialGrouping:
    """
    Implements multiple scene segmentation algorithms.
    """

    def estimate_num_scenes_geometric(self, distance_matrix):
        """
        Estimates scene count using the geometric elbow method on SVD.
        Finds the point of maximum curvature in log-scaled singular values.
        """
        singular_values = np.linalg.svd(distance_matrix, full_matrices=False, compute_uv=False)
        singular_values = singular_values[:len(singular_values) // 2]
        singular_values = np.log(singular_values + 1e-10)

        start_point = np.array([0, singular_values[0]])
        end_point = np.array([len(singular_values) - 1, singular_values[-1]])

        max_distance = 0
        elbow_point = 0
        vec_line = end_point - start_point

        for i, val in enumerate(singular_values):
            current_point = np.array([i, val])
            vec_point = current_point - start_point
            distance = np.abs(np.cross(vec_line, vec_point)) / (norm(vec_line) + 1e-10)

            if distance > max_distance:
                max_distance = distance
                elbow_point = i

        return max(elbow_point, 1)

    # =========================================================================
    # Algorithm 1: Learnable OSG (for trained model)
    # =========================================================================
    
    def blockDivideDSum(self, D, K):
        """
        OSG using sum objective (for Learnable OSG model).
        Returns boundary indices (last shot index of each scene).
        """
        N = D.shape[0]

        if N < 1 or K < 1 or N != D.shape[1]:
            return []
        if K > N:
            return np.arange(1, N + 1)
        if K == 1:
            return [N - 1]

        D_sum = self._calcDSum(D)

        C = np.zeros((N, K))
        I = np.zeros((N, K))

        for nn in range(0, N):
            C[nn, 0] = D_sum[nn, N - 1]
            I[nn, 0] = N - 1

        for kk in range(1, K):
            for nn in range(0, N - kk):
                T = np.transpose(D_sum[nn, nn:N - kk]) + C[nn + 1:N - kk + 1, kk - 1]
                I[nn, kk] = np.argmin(T)
                C[nn, kk] = T[int(I[nn, kk])]
                I[nn, kk] = I[nn, kk] + nn

        boundary_locations = np.zeros(K)
        the_prev = -1
        for kk in range(0, K):
            boundary_locations[kk] = I[int(the_prev + 1), K - kk - 1]
            the_prev = boundary_locations[kk]

        return boundary_locations

    def _calcDSum(self, D):
        """Calculates cumulative sum matrix for dynamic programming."""
        N = D.shape[0]
        D_sum = np.zeros((N, N))

        for oo in range(1, N):
            for ii in range(0, N - oo):
                D_sum[ii, ii + oo] = (
                    2 * D[ii, ii + oo]
                    + D_sum[ii, ii + oo - 1]
                    + D_sum[ii + 1, ii + oo]
                    - D_sum[ii + 1, ii + oo - 1]
                )
                D_sum[ii + oo, ii] = D_sum[ii, ii + oo]

        return D_sum

    # =========================================================================
    # Algorithm 2: OSG-DP (Classic Dynamic Programming)
    # =========================================================================
    
    def get_optimal_sequence_add(self, distance_matrix, scenes_count):
        """
        Classic OSG with dynamic programming (additive cost).
        Minimizes total intra-scene distance.
        Returns 0-based indices of last shot in each scene.
        """
        D = distance_matrix
        K = scenes_count
        N = len(D)
        
        if K >= N:
            return np.arange(N)
        if K <= 0:
            return np.array([N - 1])
            
        C = np.zeros((N, K))
        J = np.zeros((N, K), dtype=int)

        for n in range(0, N):
            C[n, 0] = np.sum(D[n:, n:])
            J[n, 0] = N - 1

        for k in range(1, K):
            for n in range(0, N):
                candidates = []
                for i in range(n, N):
                    C_prev = C[i + 1, k - 1] if i < N - 1 else 0
                    h_n_i = np.sum(D[n:i + 1, n:i + 1])
                    candidates.append(h_n_i + C_prev)
                candidates = np.array(candidates)
                C[n, k] = np.min(candidates)
                J[n, k] = np.argmin(candidates) + n

        t = np.zeros((K,), dtype=int)
        t_prev = 0
        for i in range(0, K):
            t_prev = 0 if i == 0 else t[i - 1] + 1
            t[i] = J[t_prev, K - i - 1]
        return t

    # =========================================================================
    # Algorithm 3: Spectral Clustering with Temporal Constraints
    # =========================================================================
    
    def spectral_clustering_temporal(self, distance_matrix, scenes_count, sigma=10.0):
        """
        Spectral clustering with temporal proximity weighting.
        Combines visual similarity with temporal coherence.
        Returns 0-based indices of last shot in each scene.
        """
        N = distance_matrix.shape[0]
        K = min(scenes_count, N)
        
        if K >= N:
            return np.arange(N)
        if K <= 1:
            return np.array([N - 1])

        # Convert distance to similarity
        similarity = 1.0 - np.clip(distance_matrix, 0, 1)
        
        # Create temporal affinity matrix
        temporal = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                temporal[i, j] = np.exp(-abs(i - j) ** 2 / (2 * sigma ** 2))
        
        # Combined affinity (visual + temporal)
        affinity = similarity * temporal
        np.fill_diagonal(affinity, 0)
        
        # Spectral clustering
        try:
            clustering = SpectralClustering(
                n_clusters=K,
                affinity='precomputed',
                assign_labels='kmeans',
                random_state=42
            )
            labels = clustering.fit_predict(affinity)
        except:
            labels = self._simple_temporal_clustering(N, K)
        
        # Convert cluster labels to sequential boundaries
        boundaries = self._labels_to_boundaries(labels)
        
        return np.array(boundaries)

    def _simple_temporal_clustering(self, N, K):
        """Fallback: divide shots evenly into K groups."""
        labels = np.zeros(N, dtype=int)
        shots_per_scene = N // K
        for i in range(N):
            labels[i] = min(i // shots_per_scene, K - 1)
        return labels

    def _labels_to_boundaries(self, labels):
        """Convert cluster labels to scene boundary indices."""
        N = len(labels)
        boundaries = []
        
        for i in range(N - 1):
            if labels[i] != labels[i + 1]:
                boundaries.append(i)
        boundaries.append(N - 1)
        
        return boundaries

    # =========================================================================
    # Evaluation Metrics
    # =========================================================================
    
    def FCO(self, detected, ground_truth):
        """
        Calculates F-score using Coverage and Overflow metrics.
        """
        num_shots = int(ground_truth[-1]) + 1
        num_scenes = ground_truth.size

        gt_scene_numbering = np.zeros(num_shots)
        new_scene_numbering = np.zeros(num_shots)
        gt_scene_number = 0
        new_scene_number = 0

        for shot_ind in range(num_shots):
            gt_scene_numbering[shot_ind] = gt_scene_number
            new_scene_numbering[shot_ind] = new_scene_number
            if shot_ind == ground_truth[gt_scene_number]:
                gt_scene_number += 1
            if new_scene_number < len(detected) and shot_ind == detected[new_scene_number]:
                new_scene_number += 1

        Ct = np.zeros(num_scenes)
        C = 0
        Ot = np.zeros(num_scenes)
        O = 0

        for scene_num in range(num_scenes):
            _, _, counts = np.unique(
                new_scene_numbering[gt_scene_numbering == scene_num],
                return_index=True,
                return_counts=True,
            )
            freq = np.max(counts) if counts.size > 0 else 0
            scene_size = np.sum(gt_scene_numbering == scene_num)
            Ct[scene_num] = freq / (scene_size + 1e-10)
            C += Ct[scene_num] * scene_size

            neighbor_mask = self._ismember(gt_scene_numbering, [scene_num - 1, scene_num + 1])
            if np.sum(neighbor_mask) > 0:
                Ot[scene_num] = np.sum(
                    self._ismember(
                        new_scene_numbering,
                        np.unique(new_scene_numbering[gt_scene_numbering == scene_num]),
                    ) & neighbor_mask
                ) / np.sum(neighbor_mask)
            O += Ot[scene_num] * scene_size

        C = C / num_shots
        O = O / num_shots
        F = 2 * C * (1 - O) / (C + 1 - O + 1e-10)

        return F, C, O

    def _ismember(self, A, B):
        """Helper for membership check."""
        return np.asarray([np.sum(a == B) for a in A])
