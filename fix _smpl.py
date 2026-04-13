import pickle
import numpy as np
import sys
import types
import warnings
import shutil
import os

warnings.filterwarnings('ignore')

class Ch(object):
    pass

class Select(object):
    pass

class Concatenate(object):
    pass

class MatVecMult(object):
    pass

def make_fake_module(name):
    mod = types.ModuleType(name)
    mod.Ch = Ch
    mod.array = Ch
    mod.zeros = Ch
    mod.ones = Ch
    mod.concatenate = Concatenate
    mod.sum = Ch
    mod.dot = Ch
    mod.Select = Select
    mod.MatVecMult = MatVecMult
    sys.modules[name] = mod

for name in ['chumpy','chumpy.ch','chumpy.reordering','chumpy.utils',
             'chumpy.linalg','chumpy.optimization','chumpy.checks',
             'chumpy.math_basics','chumpy.numpy_wrapper']:
    make_fake_module(name)

def convert_val(key, val):
    try:
        if hasattr(val, 'toarray'):
            print(f'  sparse→numpy: {key}')
            return val.toarray()
        elif isinstance(val, np.ndarray):
            print(f'  numpy ok:     {key} {val.shape}')
            return val
        elif isinstance(val, Select):
            if hasattr(val, 'a') and hasattr(val, 'idxs'):
                a = convert_val(key+'_a', val.a)
                if a is not None:
                    try:
                        idxs = val.idxs
                        result = np.array(a)[idxs]
                        print(f'  Select→numpy: {key} {result.shape}')
                        return result
                    except (IndexError, Exception):
                        # Index out of bounds — return raw a data
                        result = np.array(a)
                        print(f'  Select.a→numpy (raw): {key} {result.shape}')
                        return result
            print(f'  Select kept:  {key}')
            return val
        elif type(val).__name__ in ('Ch', 'Concatenate', 'MatVecMult'):
            for attr in ['r', 'x', 'v']:
                if hasattr(val, attr):
                    result = np.array(getattr(val, attr))
                    print(f'  Ch.{attr}→numpy: {key}')
                    return result
            print(f'  Ch kept:      {key}')
            return val
        else:
            print(f'  kept as-is:   {key} {type(val).__name__}')
            return val
    except Exception as e:
        print(f'  error {key}: {e}')
        return val

def fix_pkl(input_path):
    print(f'\nFixing: {input_path}')
    backup = input_path + '.bak'
    source = backup if os.path.exists(backup) else input_path
    if not os.path.exists(backup):
        shutil.copy(input_path, backup)

    with open(source, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    fixed = {key: convert_val(key, val) for key, val in data.items()}

    with open(input_path, 'wb') as f:
        pickle.dump(fixed, f)
    print(f'  Saved.')

fix_pkl('third_party/pymafx/data/smpl/MANO_RIGHT.pkl')
fix_pkl('third_party/pymafx/data/smpl/FLAME2020/FLAME_NEUTRAL.pkl')
fix_pkl('third_party/pymafx/data/smpl/SMPL_NEUTRAL.pkl')

print('\nAll done.')