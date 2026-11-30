import onnx, sys, collections
for path in sys.argv[1:]:
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    def src(v, depth=0):
        n = prod.get(v)
        if n is None: return "input/init"
        if n.op_type == "Identity" and depth < 5: return "Id>" + src(n.input[0], depth+1)
        if n.op_type in ("Relu","Sigmoid","HardSigmoid","Add","Mul","BatchNormalization","Clip") and depth < 3:
            return n.op_type + "<" + src(n.input[0], depth+1)
        return n.op_type
    cnt = collections.Counter()
    for n in g.node:
        if n.op_type != "Concat": continue
        cnt[tuple(src(i) for i in n.input)] += 1
    print(path)
    for k, v in cnt.most_common(15): print("  ", v, k)
