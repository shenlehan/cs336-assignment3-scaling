import scipy
import json
import os
from pathlib import Path
import math
import matplotlib.pyplot as plt
import numpy as np

def read_data(path):
  with open(path) as f:
    data = json.load(f)
  return data

def linear_model(X, a, log_k):
  return a * X + log_k

def plot(k, a, x, y, f):
  y_pred = f(x, a, k)
  plt.scatter(x, y, color='red', label='real data')
  plt.scatter(x, y_pred, color='blue', label='predict data')

  plt.xlabel('Compute (FLOPs)')
  plt.ylabel('Optimal Model Size (N)')
  plt.legend()
  plt.show()
  plt.savefig('./p1.png')

if __name__ == '__main__':
  data = read_data('/home/shenlehan/cs336/assignment3-scaling/data/isoflops_curves.json')
  best_runs = {}
  for run in data:
    c = run['compute_budget']
    if c not in best_runs or run['final_loss'] < best_runs[c]['final_loss']:
      best_runs[c] = run

  c_opt = np.array([run['compute_budget'] for run in best_runs.values()])
  n_opt = np.array([run['parameters'] for run in best_runs.values()])

  log_C = np.log10(c_opt)
  log_N = np.log10(n_opt)

  popt, pcov = scipy.optimize.curve_fit(linear_model, log_C, log_N)
  a_val, k_val = popt
  print(f"k: {k_val}, a: {a_val}")
  plot(k_val, a_val, log_C, log_N, linear_model)