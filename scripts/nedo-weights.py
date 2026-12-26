"""NeDO 公式の重み (.pt) を、ブラウザで読む素の float32 列 (リトルエンディアン)へ変換する。

使い方: python3 -I scripts/nedo-weights.py <checkpoint.pt> public/nedo/weights.bin
PyTorch は不要。pickle は許可した 2 つの名前しか復元しないので、任意コードは実行されない。
"""
import collections, io, math, pickle, sys, zipfile

ORDER = ['input_encoder.0', 'input_encoder.2', 'blocks.0.norm1', 'blocks.0.projection', 'blocks.0.norm2', 'blocks.0.mlp.0',
         'blocks.0.mlp.2', 'output_norm', 'direction_head.0', 'direction_head.2', 'scale_head.0', 'scale_head.2']


def load(path):
    z = zipfile.ZipFile(path)
    root = next(n for n in z.namelist() if n.endswith('/data.pkl'))[:-len('data.pkl')]

    def rebuild(storage, offset, size, stride, *_):
        want = [math.prod(size[i + 1:]) for i in range(len(size))]
        assert offset == 0 and list(stride) == want, '行優先で詰まった配列だけを扱う'
        raw = z.read(f'{root}data/{storage}'); assert len(raw) == 4 * math.prod(size)
        return tuple(size), raw

    class Safe(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ('torch._utils', '_rebuild_tensor_v2'): return rebuild
            if (module, name) == ('collections', 'OrderedDict'): return collections.OrderedDict
            if (module, name) == ('torch', 'FloatStorage'): return 'f32'
            raise pickle.UnpicklingError(f'{module}.{name}')

        def persistent_load(self, pid):
            assert pid[0] == 'storage' and pid[1] == 'f32'
            return pid[2]

    return Safe(io.BytesIO(z.read(root + 'data.pkl'))).load()


if __name__ == '__main__':
    ck = load(sys.argv[1]); net = ck['network']
    print(ck['config'])
    out = [net[f'{k}.{p}'] for k in ORDER for p in ('weight', 'bias')]
    print([a[0] for a in out], sum(len(a[1]) // 4 for a in out), 'params')
    with open(sys.argv[2], 'wb') as f: f.writelines(a[1] for a in out)
