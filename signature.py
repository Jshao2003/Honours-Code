'''
Return the path integral (as an array) of x1 with respect
to x2 on the interval [0, T] i.e. int x1 dx2.
When is_ito is true, returns the result as an Ito integral,
else it returns as a Stratanovich integral
'''
def path_integral(x1: list, x2: list, is_ito: bool = True) -> list:
    if (len(x1) != len(x2)):
        print("x1 and x2 are of different lengths!")
        print("x1 is ", x1)
        print("x2 is ", x2)
        exit()

    n = len(x1)
    sig_path = [0 for i in range(n)]
    for i in range(n - 1):
        value = x1[i] if is_ito else (x1[i] + x1[i + 1]) / 2
        sig_path[i + 1] = sig_path[i] + value * (x2[i + 1] - x2[i])
    
    return sig_path

'''
Return the signature component corresponding to the path given.
e.g. if x_array = [w1, w2] and path = [1, 2, 2], then the function
will return the signature S_122
'''
def signature_component(x_array: list, path: list, is_ito: bool = True) -> list:
    sig_path = [1 for _ in range(len(x_array[0]))]
    for num in path:
        sig_path = path_integral(sig_path, x_array[num - 1], is_ito)

    return sig_path

'''
Given the d paths in x_array, and cutoff K, returns all the
signature components in binary encoding order as an array of
length (d^(k + 1) - 1) / (d - 1). When is_ito is true, returns the
result as an Ito integral, else it is a Stratanovich integral
e.g. if x_array = [x1, x2], then the returned signatures would be
[1, S_1, S_2, S_11, S_12, S_21, S_22, S_111, S_112, ...]
'''
def complete_signature(x_array: list, K: int, is_ito: bool = True) -> list:
    queue = [[1 for _ in range(len(x_array[0]))]]
    d = len(x_array)
    # Calculated as the amount of predictors just before the K-th order
    predictor_cutoff = (d ** K - 1) / (d - 1) if (d > 1) else K
    predictor_count = 0
    signatures = []
    while len(queue) > 0:
        path = queue.pop(0)

        signatures.append(path[-1])

        predictor_count += 1

        if predictor_count <= predictor_cutoff:
            # Keep appending if we have not reached the K-th order
            for x in x_array:
                queue.append(path_integral(path, x, is_ito))
    
    return signatures