import numpy as np
from scipy.spatial import distance

def compute_ear(landmarks, eye_indices):
    p = [landmarks[i] for i in eye_indices]
    A = distance.euclidean(p[1], p[5])
    B = distance.euclidean(p[2], p[4])
    C = distance.euclidean(p[0], p[3])
    ear = (A + B) / (2.0 * C)
    return ear