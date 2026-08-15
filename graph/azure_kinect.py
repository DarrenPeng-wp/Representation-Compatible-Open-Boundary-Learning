import numpy as np
from graph import tools

num_node = 32

self_link = [(i, i) for i in range(num_node)]

# Azure Kinect 32-joint topology used by the official ANUBIS HD-GCN benchmark.
inward_ori_index = [
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 2),
    (5, 4),
    (6, 5),
    (7, 6),
    (8, 7),
    (9, 8),
    (10, 7),
    (11, 2),
    (12, 11),
    (13, 12),
    (14, 13),
    (15, 14),
    (16, 15),
    (17, 14),
    (18, 0),
    (19, 18),
    (20, 19),
    (21, 20),
    (22, 0),
    (23, 22),
    (24, 23),
    (25, 24),
    (26, 3),
    (27, 26),
    (28, 27),
    (29, 28),
    (30, 27),
    (31, 30),
]

inward = [(i, j) for (i, j) in inward_ori_index]
outward = [(j, i) for (i, j) in inward]
neighbor = inward + outward


class Graph:
    def __init__(self, labeling_mode='spatial', CoM=1):
        self.num_node = num_node
        self.self_link = self_link
        self.inward = inward
        self.outward = outward
        self.neighbor = neighbor
        self.CoM = CoM
        self.A = self.get_adjacency_matrix(labeling_mode=labeling_mode, CoM=CoM)

    def get_adjacency_matrix(self, labeling_mode='spatial', CoM=1):
        if labeling_mode == 'spatial':
            A = tools.get_spatial_graph_original(num_node, self_link, inward, outward)
            A = np.expand_dims(A, axis=0)  # (1, 3, 32, 32), consistent with official ANUBIS HD-GCN
            return A, CoM
        raise ValueError(f"Unsupported labeling_mode: {labeling_mode}")
