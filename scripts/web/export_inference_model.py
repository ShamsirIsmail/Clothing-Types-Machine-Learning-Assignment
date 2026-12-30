import sys, hashlib, keras, tensorflow as tf, numpy as np
src, out = sys.argv[1], sys.argv[2]
assert hashlib.sha256(open(src,'rb').read()).hexdigest()=='be2d2bfa9c0ab7af09ca16074f0e50eb4c4024c9c0a65d452d9fabc678a60d3e'
m = keras.saving.load_model(src)
pre = m.get_layer('input_preprocessing')
clip = pre.get_layer('pixel_clipping'); norm = pre.get_layer('mobilenet_normalization')
inp = keras.Input((224,224,3), name='image', dtype='float32')
x = norm(clip(inp))
x = m.get_layer('mobilenetv2_backbone')(x, training=False)
x = m.get_layer('global_average_pooling')(x)
outp = m.get_layer('clothing_classifier')(x)
inf = keras.Model(inp, outp, name='clothing_mobilenetv2_inference')
# weight equality
orig = {w.path:w.numpy() for w in m.weights}
for w in inf.weights:
    assert np.array_equal(orig[w.path], w.numpy()), w.path
print('weights', len(inf.weights), 'of', len(m.weights), 'identical')
x = np.random.default_rng(0).integers(0,256,(4,224,224,3)).astype('float32')
print('max diff vs original', np.abs(m.predict(x,verbose=0)-inf.predict(x,verbose=0)).max())
inf.export(out)  # SavedModel
