"""Jacobiana geométrica global 6×6, a partir da FK PoE."""
import numpy as np
from .fkine import exp_revoluta

def jacobiana(fk, q):
    """Jacobiana geométrica 6x6: velocidade linear e angular globais."""
    T = np.eye(4)
    axes, origins = [], []
    for axis, point, theta in zip(fk.eixos, fk.pontos, q-fk.qref):
        axes.append(T[:3,:3] @ axis)
        origins.append(T[:3,:3] @ point + T[:3,3])
        T = T @ exp_revoluta(axis, point, theta)
    p = (T @ fk.M)[:3,3]
    axes = np.asarray(axes); origins = np.asarray(origins)
    return np.vstack((np.cross(axes, p-origins).T, axes.T))
