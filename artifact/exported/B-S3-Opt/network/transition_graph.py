# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1):
    unsqueeze = torch.ops.aten.unsqueeze.default(arg5_1, 1);  arg5_1 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2)
    expand = torch.ops.aten.expand.default(unsqueeze_1, [-1, -1, 3]);  unsqueeze_1 = None
    gather = torch.ops.aten.gather.default(arg4_1, 1, expand);  expand = None
    squeeze = torch.ops.aten.squeeze.dim(gather, 1);  gather = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(arg9_1, 1)
    mul = torch.ops.aten.mul.Tensor(arg1_1, 1)
    add = torch.ops.aten.add.Tensor(mul, 0);  mul = None
    mul_1 = torch.ops.aten.mul.Tensor(unsqueeze_2, -1);  unsqueeze_2 = None
    add_1 = torch.ops.aten.add.Tensor(add, mul_1);  add = mul_1 = None
    add_2 = torch.ops.aten.add.Tensor(add_1, 0);  add_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(add_2, 1)
    add_3 = torch.ops.aten.add.Tensor(mul_2, 0);  mul_2 = None
    add_4 = torch.ops.aten.add.Tensor(add_3, 1);  add_3 = None
    clamp_min = torch.ops.aten.clamp_min.default(add_4, 0);  add_4 = None
    mul_3 = torch.ops.aten.mul.Tensor(clamp_min, 1);  clamp_min = None
    add_5 = torch.ops.aten.add.Tensor(mul_3, 0);  mul_3 = None
    mul_4 = torch.ops.aten.mul.Tensor(add_2, 1);  add_2 = None
    add_6 = torch.ops.aten.add.Tensor(mul_4, 0);  mul_4 = None
    add_7 = torch.ops.aten.add.Tensor(add_6, 0);  add_6 = None
    clamp_min_1 = torch.ops.aten.clamp_min.default(add_7, 0);  add_7 = None
    mul_5 = torch.ops.aten.mul.Tensor(clamp_min_1, -1);  clamp_min_1 = None
    add_8 = torch.ops.aten.add.Tensor(add_5, mul_5);  add_5 = mul_5 = None
    add_9 = torch.ops.aten.add.Tensor(add_8, 0);  add_8 = None
    _to_copy = torch.ops.aten._to_copy.default(squeeze, dtype = torch.int32);  squeeze = None
    mul_6 = torch.ops.aten.mul.Tensor(_to_copy, -1);  _to_copy = None
    add_10 = torch.ops.aten.add.Tensor(mul_6, 0);  mul_6 = None
    add_11 = torch.ops.aten.add.Tensor(add_10, 1);  add_10 = None
    clamp_min_2 = torch.ops.aten.clamp_min.default(add_11, 0);  add_11 = None
    mul_7 = torch.ops.aten.mul.Tensor(clamp_min_2, 1);  clamp_min_2 = None
    add_12 = torch.ops.aten.add.Tensor(mul_7, 0);  mul_7 = None
    add_13 = torch.ops.aten.add.Tensor(add_12, 0);  add_12 = None
    select = torch.ops.aten.select.int(add_9, 2, 0)
    select_1 = torch.ops.aten.select.int(add_9, 2, 1);  add_9 = None
    mul_8 = torch.ops.aten.mul.Tensor(add_13, 1);  add_13 = None
    add_14 = torch.ops.aten.add.Tensor(mul_8, 0);  mul_8 = None
    mul_9 = torch.ops.aten.mul.Tensor(select, 1);  select = None
    add_15 = torch.ops.aten.add.Tensor(add_14, mul_9);  add_14 = mul_9 = None
    mul_10 = torch.ops.aten.mul.Tensor(select_1, 1);  select_1 = None
    add_16 = torch.ops.aten.add.Tensor(add_15, mul_10);  add_15 = mul_10 = None
    add_17 = torch.ops.aten.add.Tensor(add_16, -2);  add_16 = None
    clamp_min_3 = torch.ops.aten.clamp_min.default(add_17, 0);  add_17 = None
    mul_11 = torch.ops.aten.mul.Tensor(clamp_min_3, 1);  clamp_min_3 = None
    add_18 = torch.ops.aten.add.Tensor(mul_11, 0);  mul_11 = None
    add_19 = torch.ops.aten.add.Tensor(add_18, 0);  add_18 = None
    cumsum = torch.ops.aten.cumsum.default(add_19, -1)
    sub = torch.ops.aten.sub.Tensor(cumsum, add_19);  cumsum = None
    clamp_max = torch.ops.aten.clamp_max.default(sub, 1);  sub = None
    mul_12 = torch.ops.aten.mul.Tensor(add_19, 1);  add_19 = None
    add_20 = torch.ops.aten.add.Tensor(mul_12, 0);  mul_12 = None
    mul_13 = torch.ops.aten.mul.Tensor(clamp_max, -1);  clamp_max = None
    add_21 = torch.ops.aten.add.Tensor(add_20, mul_13);  add_20 = mul_13 = None
    add_22 = torch.ops.aten.add.Tensor(add_21, 0);  add_21 = None
    clamp_min_4 = torch.ops.aten.clamp_min.default(add_22, 0);  add_22 = None
    mul_14 = torch.ops.aten.mul.Tensor(clamp_min_4, 1);  clamp_min_4 = None
    add_23 = torch.ops.aten.add.Tensor(mul_14, 0);  mul_14 = None
    add_24 = torch.ops.aten.add.Tensor(add_23, 0);  add_23 = None
    _to_copy_1 = torch.ops.aten._to_copy.default(add_24, dtype = torch.bool)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(arg3_1, 1)
    bitwise_not = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
    bitwise_and = torch.ops.aten.bitwise_and.Tensor(_to_copy_1, bitwise_not);  _to_copy_1 = bitwise_not = None
    sum_1 = torch.ops.aten.sum.dim_IntList(bitwise_and, [-1], dtype = torch.int64)
    clamp_max_1 = torch.ops.aten.clamp_max.default(sum_1, 1);  sum_1 = None
    _to_copy_2 = torch.ops.aten._to_copy.default(add_24, dtype = torch.bool);  add_24 = None
    any_1 = torch.ops.aten.any.dim(_to_copy_2, -1);  _to_copy_2 = None
    bitwise_not_1 = torch.ops.aten.bitwise_not.default(any_1);  any_1 = None
    bitwise_or = torch.ops.aten.bitwise_or.Tensor(arg3_1, bitwise_not_1);  arg3_1 = bitwise_not_1 = None
    add_25 = torch.ops.aten.add.Tensor(arg6_1, 1);  arg6_1 = None
    mul_15 = torch.ops.aten.mul.Tensor(bitwise_and, add_25);  add_25 = None
    sum_2 = torch.ops.aten.sum.dim_IntList(mul_15, [-1], True);  mul_15 = None
    sub_1 = torch.ops.aten.sub.Tensor(sum_2, 1);  sum_2 = None
    scatter = torch.ops.aten.scatter.src(arg0_1, 1, unsqueeze, sub_1);  arg0_1 = unsqueeze = sub_1 = None
    _to_copy_3 = torch.ops.aten._to_copy.default(clamp_max_1, dtype = torch.int32);  clamp_max_1 = None
    mul_16 = torch.ops.aten.mul.Tensor(arg2_1, 1);  arg2_1 = None
    add_26 = torch.ops.aten.add.Tensor(mul_16, 0);  mul_16 = None
    mul_17 = torch.ops.aten.mul.Tensor(_to_copy_3, 1);  _to_copy_3 = None
    add_27 = torch.ops.aten.add.Tensor(add_26, mul_17);  add_26 = mul_17 = None
    add_28 = torch.ops.aten.add.Tensor(add_27, 0);  add_27 = None
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(bitwise_and, 1)
    _to_copy_4 = torch.ops.aten._to_copy.default(arg4_1, dtype = torch.int32)
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(arg8_1, 2);  arg8_1 = None
    _to_copy_5 = torch.ops.aten._to_copy.default(unsqueeze_5, dtype = torch.int32);  unsqueeze_5 = None
    mul_18 = torch.ops.aten.mul.Tensor(_to_copy_4, 1)
    add_29 = torch.ops.aten.add.Tensor(mul_18, 0);  mul_18 = None
    mul_19 = torch.ops.aten.mul.Tensor(_to_copy_5, 1)
    add_30 = torch.ops.aten.add.Tensor(add_29, mul_19);  add_29 = mul_19 = None
    add_31 = torch.ops.aten.add.Tensor(add_30, 0);  add_30 = None
    clamp_min_5 = torch.ops.aten.clamp_min.default(add_31, 0);  add_31 = None
    mul_20 = torch.ops.aten.mul.Tensor(clamp_min_5, 1);  clamp_min_5 = None
    add_32 = torch.ops.aten.add.Tensor(mul_20, 0);  mul_20 = None
    mul_21 = torch.ops.aten.mul.Tensor(_to_copy_4, 1);  _to_copy_4 = None
    add_33 = torch.ops.aten.add.Tensor(mul_21, 0);  mul_21 = None
    mul_22 = torch.ops.aten.mul.Tensor(_to_copy_5, 1);  _to_copy_5 = None
    add_34 = torch.ops.aten.add.Tensor(add_33, mul_22);  add_33 = mul_22 = None
    add_35 = torch.ops.aten.add.Tensor(add_34, -1);  add_34 = None
    clamp_min_6 = torch.ops.aten.clamp_min.default(add_35, 0);  add_35 = None
    mul_23 = torch.ops.aten.mul.Tensor(clamp_min_6, -1);  clamp_min_6 = None
    add_36 = torch.ops.aten.add.Tensor(add_32, mul_23);  add_32 = mul_23 = None
    add_37 = torch.ops.aten.add.Tensor(add_36, 0);  add_36 = None
    _to_copy_6 = torch.ops.aten._to_copy.default(add_37, dtype = torch.bool);  add_37 = None
    where = torch.ops.aten.where.self(unsqueeze_4, _to_copy_6, arg4_1);  unsqueeze_4 = _to_copy_6 = arg4_1 = None
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(bitwise_and, 2);  bitwise_and = None
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(arg9_1, 1);  arg9_1 = None
    mul_24 = torch.ops.aten.mul.Tensor(unsqueeze_6, unsqueeze_7);  unsqueeze_6 = unsqueeze_7 = None
    mul_25 = torch.ops.aten.mul.Tensor(arg1_1, 1);  arg1_1 = None
    add_38 = torch.ops.aten.add.Tensor(mul_25, 0);  mul_25 = None
    mul_26 = torch.ops.aten.mul.Tensor(mul_24, -1);  mul_24 = None
    add_39 = torch.ops.aten.add.Tensor(add_38, mul_26);  add_38 = mul_26 = None
    add_40 = torch.ops.aten.add.Tensor(add_39, 0);  add_39 = None
    return (scatter, add_40, add_28, bitwise_or, where)
    