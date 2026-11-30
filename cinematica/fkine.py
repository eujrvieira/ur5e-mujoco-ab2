"""Projeto 2 ECOM062 — Parte A: FK por produto de exponenciais.
Validação: python -m testes.validar_cinematica_direta
A cinemática usa somente a geometria estática do MJCF compilado.
O mj_forward é usado exclusivamente na validação contra o simulador.
Todas as poses estão no referencial global da cena; no modelo original,
a base é fixa. Angulos das juntas em radianos; comprimentos em metros.
"""
from pathlib import Path
import argparse
import csv
import numpy as np
import mujoco

NOMES = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
         'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
BASE = Path(__file__).resolve().parents[1]
PADRAO = BASE / 'mujoco_menagerie' / 'universal_robots_ur5e' / 'ur5e.xml'


def skew(a):
    x, y, z = a
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.]])


def quat_rot(q):
    """Quaternion MJCF (w,x,y,z) -> matriz de rotação."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    v = np.array([x, y, z]); V = skew(v)
    return np.eye(3) + 2*w*V + 2*V@V


def homog(R, p):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T


def exp_revoluta(eixo, ponto, angulo):
    """Rotação em torno de uma reta, por Rodrigues (exponencial SE(3))."""
    W = skew(eixo)
    R = np.eye(3) + np.sin(angulo)*W + (1-np.cos(angulo))*(W@W)
    return homog(R, (np.eye(3)-R) @ ponto)


class CinematicaUR5e:
    def __init__(self, model):
        self.model = model
        self.jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in NOMES]
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'attachment_site')
        if min(self.jids) < 0 or self.site < 0:
            raise ValueError('Modelo sem as seis juntas esperadas ou attachment_site.')
        self.addrs = np.array([model.jnt_qposadr[j] for j in self.jids], int)
        self.qref = model.qpos0[self.addrs].copy()
        # Reconstrói os referenciais na configuração de referência do MJCF
        # a partir dos offsets e quaternions FIXOS dos corpos.
        cadeia = []
        b = int(model.site_bodyid[self.site])
        while b != 0:
            cadeia.append(b); b = int(model.body_parentid[b])
        T = np.eye(4); eixos = []; pontos = []; ids = []
        for b in reversed(cadeia):
            if model.body_mocapid[b] >= 0:
                raise ValueError('A cadeia do efetuador não deve conter corpo mocap.')
            T = T @ homog(quat_rot(model.body_quat[b]), model.body_pos[b])
            for j in range(int(model.body_jntadr[b]), int(model.body_jntadr[b])+int(model.body_jntnum[b])):
                if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                    raise ValueError('A cadeia deve conter apenas juntas revolutas.')
                eixo = T[:3,:3] @ model.jnt_axis[j]
                eixos.append(eixo / np.linalg.norm(eixo))
                pontos.append(T[:3,:3] @ model.jnt_pos[j] + T[:3,3])
                ids.append(j)
        if ids != self.jids:
            raise ValueError(f'Ordem da cadeia inesperada: {ids} != {self.jids}')
        self.eixos = np.array(eixos); self.pontos = np.array(pontos)
        self.M = T @ homog(quat_rot(model.site_quat[self.site]), model.site_pos[self.site])

    def fkine(self, q):
        """T(q)=exp(S1*theta1)...exp(S6*theta6) M, sem mj_forward."""
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError('q precisa conter seis ângulos finitos em radianos.')
        T = np.eye(4)
        for eixo, ponto, theta in zip(self.eixos, self.pontos, q-self.qref):
            T = T @ exp_revoluta(eixo, ponto, theta)
        return T @ self.M


def erro_pose(Tcalc, Tsim):
    ep = np.linalg.norm(Tcalc[:3,3]-Tsim[:3,3])*1000
    R = Tcalc[:3,:3].T @ Tsim[:3,:3]
    eo = np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1)))
    return float(ep), float(eo)

