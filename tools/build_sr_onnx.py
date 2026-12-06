"""Convert the official realesr-general-x4v3.pth (SRVGGNetCompact) to ONNX
without torch: a restricted unpickler reads the weights, onnx.helper builds the graph."""
import sys, zipfile, pickle, collections, numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper

pth, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(pth)
prefix = z.namelist()[0].split('/')[0]
DT = {'FloatStorage': np.float32, 'HalfStorage': np.float16}

class Storage:
    def __init__(self, name): self.name = name

def rebuild_tensor_v2(storage, offset, size, stride, *a):
    dtype, key = storage
    buf = np.frombuffer(z.read(f'{prefix}/data/{key}'), dtype=dtype)
    n = int(np.prod(size)) if size else 1
    arr = buf[offset:offset + n] if all(True for _ in [0]) else None
    # weights are contiguous; verify stride matches C-order
    exp = []; acc = 1
    for s in reversed(size): exp.insert(0, acc); acc *= s
    assert list(stride) == exp or n <= 1, (size, stride)
    return arr.reshape(size).astype(np.float32)

class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
        if mod == 'torch._utils' and name == '_rebuild_tensor_v2': return rebuild_tensor_v2
        if mod == 'torch' and name in DT: return name
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')
    def persistent_load(self, pid):
        _, stype, key, loc, numel = pid
        return (DT[stype], key)

sd = U(z.open(f'{prefix}/data.pkl')).load()
if 'params' in sd: sd = sd['params']
keys = list(sd.keys()); print(len(keys), keys[:4], keys[-2:])

nodes, inits = [], []
def init(name, arr): inits.append(numpy_helper.from_array(arr.astype(np.float32), name)); return name
x = 'input'
idxs = sorted({int(k.split('.')[1]) for k in keys})
cur = x
for i in idxs:
    w = sd[f'body.{i}.weight']
    if w.ndim == 4:  # conv
        b = sd[f'body.{i}.bias']
        o = f'c{i}'
        nodes.append(helper.make_node('Conv', [cur, init(f'w{i}', w), init(f'b{i}', b)], [o], pads=[1,1,1,1], kernel_shape=[3,3]))
        cur = o
    else:  # prelu, slope per channel
        o = f'p{i}'
        nodes.append(helper.make_node('PRelu', [cur, init(f's{i}', w.reshape(-1,1,1))], [o]))
        cur = o
nodes.append(helper.make_node('DepthToSpace', [cur], ['ps'], blocksize=4, mode='CRD'))
nodes.append(helper.make_node('Resize', [x, '', init('scales', np.array([1,1,4,4], np.float32))], ['base'], mode='nearest'))
nodes.append(helper.make_node('Add', ['ps', 'base'], ['output']))
g = helper.make_graph(nodes, 'srvgg', [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1,3,'h','w'])],
                      [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1,3,'H','W'])], inits)
m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
onnx.checker.check_model(m); onnx.save(m, out); print('saved', out)
