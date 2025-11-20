import random
import numpy as np
from typing import Callable
import json
from sklearn.preprocessing import normalize


from signature import signature_component

'''
Takes in the dimension of paths, and an index, returns the
corresponding path the index corresponds to.
e.g. For d = 2,
Index | Full Sig | Path (Returned by this function)
  0   | 1        | []
  1   | S_1      | [1]
  2   | S_2      | [2]
  3   | S_11     | [1, 1]
  4   | S_12     | [1, 2]
  5   | S_21     | [2, 1]
  6   | S_22     | [2, 2]
  7   | S_111    | [1, 1, 1]
  8   | S_112    | [1, 1, 2]
'''
def convert_index_to_path(d: int, index: int) -> list:    
    if d == 0:
        print("Cannot have base 0")
        exit()

    if d == 1:
        return [1 for _ in range(index)]

    # Find first value of k where d^k <= index + 1 < d^(k + 1)
    k = 1
    while (index + 1 >= d ** k):
        k += 1

    num_integrals = k - 1
    remainder = index + 1 - d ** num_integrals

    res = []

    # Convert input number is given base 
    # by repeatedly dividing it by base 
    # and taking remainder
    while (remainder > 0):
        res += [remainder % d]
        remainder = int(remainder / d)

    # Pad result to required number of integrals
    while len(res) < num_integrals:
        res.append(0)

    # Reverse array
    return [x + 1 for x in res[::-1]]

'''
Generates q paths for signature component
------------------------- Parameters -------------------------
    d: dimension of paths
    K: cutoff for signature
    q: number of random paths to generate
'''
def choose_predictor_paths(d: int, K: int, q: int) -> list:
    m = (d ** (K + 1) - 1) / (d - 1) - 1
    indices = []
    while len(indices) < q:
        new_index = random.randint(0, m)
        if new_index not in indices:
            indices.append(new_index)
    
    return [convert_index_to_path(d, x) for x in sorted(indices)]

'''
Randomly generates q coefficients from the standard normal distribution
'''
def generate_coefficients(q: int) -> list:
    return [np.random.standard_normal() for _ in range(q)]

def generate_samples(n: int, T: float, pred_paths: list, beta: list,
                     size: int, error_std_dev: float, is_ito: bool, path_fn: Callable) -> list:
    y = []
    x = []
    for _ in range(size):
        paths = path_fn(n, T)

        x_sample = [signature_component(paths, x, is_ito)[-1] for x in pred_paths]
        x.append(x_sample)

        y_sample = np.dot(np.array(beta), np.array(x_sample)) + np.random.normal(0, error_std_dev)
        y.append(y_sample)

    x = normalize(x, axis=0, norm='l2')

    return (np.array(x), np.array(y))

'''
Given __file__ object, returns path relative to parent folder
'''
def get_file_name(file_path):
    file_path_components = file_path.split('/')
    
    index = file_path_components.index('Code')
    
    new_path_list = '/'.join(file_path_components[index + 1:])
    
    file_name_and_extension = new_path_list.rsplit('.', 1)

    return file_name_and_extension[0]

'''
Given relative path to parent folder, and data, dumps into 
a txt file with the path
'''
def dump_data_txt(file_path, data):
    with open(f"{file_path}.txt", "w+") as f:
        json.dump(data, f, indent=2)
        f.write("\n")

'''
Given length (dimension of time augmented process) and the cutoff,
generate all possible multi-indices that 
'''
def all_orderings_with_repeats(length, cutoff):
    if cutoff == 0:
        return [[]]

    numbers = [i for i in range(1, length + 1)]

    queue = [[x] for x in numbers]
    all_orderings = [[]] + queue

    if cutoff == 1:
        return all_orderings

    while len(all_orderings) != length ** (cutoff - 1) / (cutoff - 1) and len(queue) != 0:
        elem = queue.pop(0)
        if len(elem) < cutoff:
            for x in numbers:
                all_orderings.append(elem + [x])
                queue.append(elem + [x])
    
    return all_orderings