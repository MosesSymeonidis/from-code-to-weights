# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1):
    unsqueeze = torch.ops.aten.unsqueeze.default(arg5_1, 1);  arg5_1 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2)
    expand = torch.ops.aten.expand.default(unsqueeze_1, [-1, -1, 3]);  unsqueeze_1 = None
    gather = torch.ops.aten.gather.default(arg4_1, 1, expand);  expand = None
    squeeze = torch.ops.aten.squeeze.dim(gather, 1);  gather = None
    mul = torch.ops.aten.mul.Tensor(squeeze, -1);  squeeze = None
    add = torch.ops.aten.add.Tensor(mul, 0);  mul = None
    add_1 = torch.ops.aten.add.Tensor(add, 1);  add = None
    clamp_min = torch.ops.aten.clamp_min.default(add_1, 0);  add_1 = None
    cumsum = torch.ops.aten.cumsum.default(clamp_min, -1)
    sub = torch.ops.aten.sub.Tensor(cumsum, clamp_min);  cumsum = None
    clamp_max = torch.ops.aten.clamp_max.default(sub, 1);  sub = None
    mul_1 = torch.ops.aten.mul.Tensor(clamp_min, 1);  clamp_min = None
    add_2 = torch.ops.aten.add.Tensor(mul_1, 0);  mul_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(clamp_max, -1);  clamp_max = None
    add_3 = torch.ops.aten.add.Tensor(add_2, mul_2);  add_2 = mul_2 = None
    add_4 = torch.ops.aten.add.Tensor(add_3, 0);  add_3 = None
    clamp_min_1 = torch.ops.aten.clamp_min.default(add_4, 0);  add_4 = None
    _to_copy = torch.ops.aten._to_copy.default(clamp_min_1, dtype = torch.bool)
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(arg3_1, 1)
    bitwise_not = torch.ops.aten.bitwise_not.default(unsqueeze_2);  unsqueeze_2 = None
    bitwise_and = torch.ops.aten.bitwise_and.Tensor(_to_copy, bitwise_not);  _to_copy = bitwise_not = None
    sum_1 = torch.ops.aten.sum.dim_IntList(bitwise_and, [-1], dtype = torch.int64)
    clamp_max_1 = torch.ops.aten.clamp_max.default(sum_1, 1);  sum_1 = None
    _to_copy_1 = torch.ops.aten._to_copy.default(clamp_min_1, dtype = torch.bool);  clamp_min_1 = None
    any_1 = torch.ops.aten.any.dim(_to_copy_1, -1);  _to_copy_1 = None
    bitwise_not_1 = torch.ops.aten.bitwise_not.default(any_1);  any_1 = None
    bitwise_or = torch.ops.aten.bitwise_or.Tensor(arg3_1, bitwise_not_1);  arg3_1 = bitwise_not_1 = None
    add_5 = torch.ops.aten.add.Tensor(arg6_1, 1);  arg6_1 = None
    mul_3 = torch.ops.aten.mul.Tensor(bitwise_and, add_5);  add_5 = None
    sum_2 = torch.ops.aten.sum.dim_IntList(mul_3, [-1], True);  mul_3 = None
    sub_1 = torch.ops.aten.sub.Tensor(sum_2, 1);  sum_2 = None
    scatter = torch.ops.aten.scatter.src(arg0_1, 1, unsqueeze, sub_1);  arg0_1 = unsqueeze = sub_1 = None
    add_6 = torch.ops.aten.add.Tensor(arg2_1, clamp_max_1);  arg2_1 = clamp_max_1 = None
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(arg8_1, 2)
    expand_1 = torch.ops.aten.expand.default(unsqueeze_3, [-1, -1, 3]);  unsqueeze_3 = None
    gather_1 = torch.ops.aten.gather.default(arg4_1, 1, expand_1)
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(bitwise_and, 1);  bitwise_and = None
    _to_copy_2 = torch.ops.aten._to_copy.default(unsqueeze_4, dtype = torch.int32);  unsqueeze_4 = None
    mul_4 = torch.ops.aten.mul.Tensor(gather_1, 1)
    add_7 = torch.ops.aten.add.Tensor(mul_4, 0);  mul_4 = None
    mul_5 = torch.ops.aten.mul.Tensor(_to_copy_2, 1);  _to_copy_2 = None
    add_8 = torch.ops.aten.add.Tensor(add_7, mul_5);  add_7 = mul_5 = None
    add_9 = torch.ops.aten.add.Tensor(add_8, 0);  add_8 = None
    sub_2 = torch.ops.aten.sub.Tensor(add_9, gather_1);  add_9 = gather_1 = None
    ne = torch.ops.aten.ne.Scalar(arg8_1, 4);  arg8_1 = None
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(ne, 2);  ne = None
    mul_6 = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_5);  sub_2 = unsqueeze_5 = None
    scatter_add = torch.ops.aten.scatter_add.default(arg4_1, 1, expand_1, mul_6);  arg4_1 = expand_1 = mul_6 = None
    return (scatter, arg1_1, add_6, bitwise_or, scatter_add)
    