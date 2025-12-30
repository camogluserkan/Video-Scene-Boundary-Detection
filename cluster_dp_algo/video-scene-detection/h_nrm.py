"""Contains methods which help to split shots into scenes using the H_nrm cost function."""

from typing import Set
import gc
import numpy as np
from memorize import memorize
from tqdm import tqdm


def distance_sum(distance_matrix: np.ndarray, j1: int, j2: int) -> float:
    """
    Get sum of distances in square of size j2-j1 located in [j1;j2] position.

    :param distance_matrix: pairwise distances matrix
    :param j1: first index
    :param j2: second index
    :return: sum of distances
    """
    return np.sum(distance_matrix[(j1 - 1):j2, (j1 - 1):j2])


@memorize()
def get_embedded_areas_sums(parent_square_size: int, embedded_squares_count: int) -> Set[int]:
    """
    Get the set of all possible areas which can found by dividing a square of the sizeparent_square_size
    into embedded_squares_count subsquares. The function works in the recursive manner.

    :param parent_square_size: size of the parent square
    :param embedded_squares_count: count of parts to divide
    :return: set of possible areas
    """
    if embedded_squares_count == 0:
        return {0}
    if embedded_squares_count == 1:
        return {parent_square_size ** 2}
    if parent_square_size / embedded_squares_count < 1:
        return set()

    sums = set()
    for i in range(int(round(parent_square_size / 2))):
        area = (i + 1) ** 2
        for ps in get_embedded_areas_sums(parent_square_size - i - 1, embedded_squares_count - 1):
            sums.add(area + ps)
    return sums


def get_optimal_sequence_nrm(distance_matrix: np.ndarray, scenes_count: int) -> np.ndarray:
    """
   Divide shots into scenes using the H_nrm cost function.

    More info in article: https://www.ibm.com/blogs/research/2018/09/video-scene-detection/

    :param distance_matrix: matrix of pairwise distances between shots
    :param scenes_count: number of resulting scenes
    :return: indexes of the last shot of each scene
    """
    # Use float32 to save memory
    D = distance_matrix.astype(np.float32)
    K = scenes_count
    N = D.shape[0]
    
    # Pre-allocate dictionaries? No, sparse. But we can monitor their size.
    C, J, P = {}, {}, {}

    print(f"[OSG] Initialization (k=1, N={N})...")
    k = 1
    # Add progress bar
    for n in tqdm(range(1, N + 1), desc="Init k=1"):
        _area = (N - n + 1) ** 2
        for p in get_embedded_areas_sums(n - 1, K - k):
            _dist = distance_sum(D, n, N)
            key = (n, k, p)
            J[key] = N
            P[key] = _area
            C[key] = _dist / (p + _area)

    print(f"[OSG] Main Loop (K={K})...")
    for k in range(2, K + 1):
        print(f"[OSG] Processing k={k}/{K}...")
        # Force garbage collection
        gc.collect()
        
        for n in tqdm(range(1, N), desc=f"  k={k}"):
            if (N - n + 1) < k:
                continue

            # This inner loop over 'p' can be huge.
            # We can't easily progress bar it because it's a set generator
            possible_ps = get_embedded_areas_sums(n - 1, K - k)
            
            for p in possible_ps:
                min_C = np.inf
                min_i = np.iinfo(np.int32).max
                
                # Optimized inner loop range
                # Only iterate valid 'i' values
                start_i = n
                end_i = N - (k - 1) + 1 # Ensure enough shots left for k-1 scenes
                
                if start_i >= end_i: 
                     continue

                for i in range(start_i, end_i):
                    cur_area = (i - n + 1) ** 2
                    
                    # Check if next state exists before calculation to save time
                    next_key = (i + 1, k - 1, p + cur_area)
                    if next_key not in P:
                        continue
                        
                    next_area = P[next_key]
                    
                    # distance_sum is fast but repeated calls add up.
                    # optimize: slicing is fast in numpy
                    d_sum = np.sum(D[(n-1):i, (n-1):i])
                    
                    G = d_sum / (p + cur_area + next_area)
                    c = G + C.get((i + 1, k - 1, p + cur_area), 0)

                    if c < min_C:
                        min_C = c
                        min_i = i

                key = (n, k, p)
                C[key] = min_C
                J[key] = min_i
                
                # Recursively calculate P for the current state based on optimal i
                if min_i != np.iinfo(np.int32).max:
                     next_p_key = (min_i + 1, k - 1, p + (min_i - n + 1) ** 2)
                     P[key] = (min_i - n + 1) ** 2 + P.get(next_p_key, 0)
                else:
                     P[key] = 0 # Should not happen ideally if logic is correct

    print("[OSG] Backtracking...")
    t = [0]
    P_tot = 0
    for i in range(1, K + 1):
        # Safety check for backtracking
        key = (t[-1] + 1, K - i + 1, P_tot)
        if key not in J:
            print(f"Warning: Backtracking key {key} not found! Breaking.")
            break
            
        t.append(J[key])
        P_tot += (t[-1] - t[-2]) ** 2
        
    return np.array(t[1:]) - 1

