# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1):
    unsqueeze = torch.ops.aten.unsqueeze.default(arg4_1, 1);  arg4_1 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(arg0_1, 2)
    eq = torch.ops.aten.eq.Tensor(unsqueeze_1, arg5_1);  unsqueeze_1 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(arg8_1, 2);  arg8_1 = None
    bitwise_and = torch.ops.aten.bitwise_and.Tensor(eq, unsqueeze_2);  unsqueeze_2 = None
    sum_1 = torch.ops.aten.sum.dim_IntList(bitwise_and, [1]);  bitwise_and = None
    mul = torch.ops.aten.mul.Tensor(sum_1, 1)
    add = torch.ops.aten.add.Tensor(mul, 0);  mul = None
    clamp_min = torch.ops.aten.clamp_min.default(add, 0);  add = None
    mul_1 = torch.ops.aten.mul.Tensor(clamp_min, -1);  clamp_min = None
    add_1 = torch.ops.aten.add.Tensor(mul_1, 0);  mul_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(sum_1, 1);  sum_1 = None
    add_2 = torch.ops.aten.add.Tensor(mul_2, -1);  mul_2 = None
    clamp_min_1 = torch.ops.aten.clamp_min.default(add_2, 0);  add_2 = None
    mul_3 = torch.ops.aten.mul.Tensor(clamp_min_1, 1);  clamp_min_1 = None
    add_3 = torch.ops.aten.add.Tensor(add_1, mul_3);  add_1 = mul_3 = None
    add_4 = torch.ops.aten.add.Tensor(add_3, 1);  add_3 = None
    select = torch.ops.aten.select.int(arg1_1, 2, 0)
    select_1 = torch.ops.aten.select.int(arg1_1, 2, 1)
    slice_1 = torch.ops.aten.slice.Tensor(arg9_1, 1, 0, 1)
    slice_2 = torch.ops.aten.slice.Tensor(arg9_1, 1, 1, 9223372036854775807)
    mul_4 = torch.ops.aten.mul.Tensor(select, 1);  select = None
    add_5 = torch.ops.aten.add.Tensor(mul_4, 0);  mul_4 = None
    mul_5 = torch.ops.aten.mul.Tensor(select_1, 0);  select_1 = None
    add_6 = torch.ops.aten.add.Tensor(add_5, mul_5);  add_5 = mul_5 = None
    mul_6 = torch.ops.aten.mul.Tensor(slice_1, -1);  slice_1 = None
    add_7 = torch.ops.aten.add.Tensor(add_6, mul_6);  add_6 = mul_6 = None
    mul_7 = torch.ops.aten.mul.Tensor(slice_2, 0);  slice_2 = None
    add_8 = torch.ops.aten.add.Tensor(add_7, mul_7);  add_7 = mul_7 = None
    add_9 = torch.ops.aten.add.Tensor(add_8, 0);  add_8 = None
    mul_8 = torch.ops.aten.mul.Tensor(add_9, 1)
    add_10 = torch.ops.aten.add.Tensor(mul_8, 1);  mul_8 = None
    clamp_min_2 = torch.ops.aten.clamp_min.default(add_10, 0);  add_10 = None
    mul_9 = torch.ops.aten.mul.Tensor(clamp_min_2, 1);  clamp_min_2 = None
    add_11 = torch.ops.aten.add.Tensor(mul_9, 0);  mul_9 = None
    mul_10 = torch.ops.aten.mul.Tensor(add_9, 1);  add_9 = None
    add_12 = torch.ops.aten.add.Tensor(mul_10, 0);  mul_10 = None
    clamp_min_3 = torch.ops.aten.clamp_min.default(add_12, 0);  add_12 = None
    mul_11 = torch.ops.aten.mul.Tensor(clamp_min_3, -1);  clamp_min_3 = None
    add_13 = torch.ops.aten.add.Tensor(add_11, mul_11);  add_11 = mul_11 = None
    add_14 = torch.ops.aten.add.Tensor(add_13, 0);  add_13 = None
    select_2 = torch.ops.aten.select.int(arg1_1, 2, 0)
    select_3 = torch.ops.aten.select.int(arg1_1, 2, 1)
    slice_3 = torch.ops.aten.slice.Tensor(arg9_1, 1, 0, 1)
    slice_4 = torch.ops.aten.slice.Tensor(arg9_1, 1, 1, 9223372036854775807)
    mul_12 = torch.ops.aten.mul.Tensor(select_2, 0);  select_2 = None
    add_15 = torch.ops.aten.add.Tensor(mul_12, 0);  mul_12 = None
    mul_13 = torch.ops.aten.mul.Tensor(select_3, 1);  select_3 = None
    add_16 = torch.ops.aten.add.Tensor(add_15, mul_13);  add_15 = mul_13 = None
    mul_14 = torch.ops.aten.mul.Tensor(slice_3, 0);  slice_3 = None
    add_17 = torch.ops.aten.add.Tensor(add_16, mul_14);  add_16 = mul_14 = None
    mul_15 = torch.ops.aten.mul.Tensor(slice_4, -1);  slice_4 = None
    add_18 = torch.ops.aten.add.Tensor(add_17, mul_15);  add_17 = mul_15 = None
    add_19 = torch.ops.aten.add.Tensor(add_18, 0);  add_18 = None
    mul_16 = torch.ops.aten.mul.Tensor(add_19, 1)
    add_20 = torch.ops.aten.add.Tensor(mul_16, 1);  mul_16 = None
    clamp_min_4 = torch.ops.aten.clamp_min.default(add_20, 0);  add_20 = None
    mul_17 = torch.ops.aten.mul.Tensor(clamp_min_4, 1);  clamp_min_4 = None
    add_21 = torch.ops.aten.add.Tensor(mul_17, 0);  mul_17 = None
    mul_18 = torch.ops.aten.mul.Tensor(add_19, 1);  add_19 = None
    add_22 = torch.ops.aten.add.Tensor(mul_18, 0);  mul_18 = None
    clamp_min_5 = torch.ops.aten.clamp_min.default(add_22, 0);  add_22 = None
    mul_19 = torch.ops.aten.mul.Tensor(clamp_min_5, -1);  clamp_min_5 = None
    add_23 = torch.ops.aten.add.Tensor(add_21, mul_19);  add_21 = mul_19 = None
    add_24 = torch.ops.aten.add.Tensor(add_23, 0);  add_23 = None
    sum_2 = torch.ops.aten.sum.dim_IntList(eq, [1]);  eq = None
    mul_20 = torch.ops.aten.mul.Tensor(sum_2, 1)
    add_25 = torch.ops.aten.add.Tensor(mul_20, 0);  mul_20 = None
    clamp_min_6 = torch.ops.aten.clamp_min.default(add_25, 0);  add_25 = None
    mul_21 = torch.ops.aten.mul.Tensor(clamp_min_6, -1);  clamp_min_6 = None
    add_26 = torch.ops.aten.add.Tensor(mul_21, 0);  mul_21 = None
    mul_22 = torch.ops.aten.mul.Tensor(sum_2, 1)
    add_27 = torch.ops.aten.add.Tensor(mul_22, -1);  mul_22 = None
    clamp_min_7 = torch.ops.aten.clamp_min.default(add_27, 0);  add_27 = None
    mul_23 = torch.ops.aten.mul.Tensor(clamp_min_7, 1);  clamp_min_7 = None
    add_28 = torch.ops.aten.add.Tensor(add_26, mul_23);  add_26 = mul_23 = None
    add_29 = torch.ops.aten.add.Tensor(add_28, 1);  add_28 = None
    unbind = torch.ops.aten.unbind.int(arg11_1, -1);  arg11_1 = None
    getitem = unbind[0]
    getitem_1 = unbind[1]
    getitem_2 = unbind[2]
    getitem_3 = unbind[3]
    getitem_4 = unbind[4];  unbind = None
    gather = torch.ops.aten.gather.default(arg0_1, 1, getitem);  getitem = None
    eq_1 = torch.ops.aten.eq.Tensor(gather, getitem_1);  gather = None
    _to_copy = torch.ops.aten._to_copy.default(eq_1, dtype = torch.int64);  eq_1 = None
    mul_24 = torch.ops.aten.mul.Tensor(_to_copy, getitem_4);  _to_copy = getitem_4 = None
    zeros_like = torch.ops.aten.zeros_like.default(sum_2, pin_memory = False)
    mul_25 = torch.ops.aten.mul.Tensor(mul_24, getitem_2);  getitem_2 = None
    scatter_add = torch.ops.aten.scatter_add.default(zeros_like, 1, getitem_1, mul_25);  mul_25 = None
    mul_26 = torch.ops.aten.mul.Tensor(mul_24, getitem_3);  getitem_3 = None
    scatter_add_1 = torch.ops.aten.scatter_add.default(zeros_like, 1, getitem_1, mul_26);  mul_26 = None
    scatter_add_2 = torch.ops.aten.scatter_add.default(zeros_like, 1, getitem_1, mul_24);  zeros_like = getitem_1 = mul_24 = None
    mul_27 = torch.ops.aten.mul.Tensor(sum_2, 2);  sum_2 = None
    sub = torch.ops.aten.sub.Tensor(mul_27, scatter_add_2);  mul_27 = scatter_add_2 = None
    mul_28 = torch.ops.aten.mul.Tensor(sub, 1)
    add_30 = torch.ops.aten.add.Tensor(mul_28, 0);  mul_28 = None
    clamp_min_8 = torch.ops.aten.clamp_min.default(add_30, 0);  add_30 = None
    mul_29 = torch.ops.aten.mul.Tensor(clamp_min_8, -1);  clamp_min_8 = None
    add_31 = torch.ops.aten.add.Tensor(mul_29, 0);  mul_29 = None
    mul_30 = torch.ops.aten.mul.Tensor(sub, 1);  sub = None
    add_32 = torch.ops.aten.add.Tensor(mul_30, -1);  mul_30 = None
    clamp_min_9 = torch.ops.aten.clamp_min.default(add_32, 0);  add_32 = None
    mul_31 = torch.ops.aten.mul.Tensor(clamp_min_9, 1);  clamp_min_9 = None
    add_33 = torch.ops.aten.add.Tensor(add_31, mul_31);  add_31 = mul_31 = None
    add_34 = torch.ops.aten.add.Tensor(add_33, 1);  add_33 = None
    mul_32 = torch.ops.aten.mul.Tensor(arg10_1, 1);  arg10_1 = None
    add_35 = torch.ops.aten.add.Tensor(mul_32, 0);  mul_32 = None
    mul_33 = torch.ops.aten.mul.Tensor(add_14, 1);  add_14 = None
    add_36 = torch.ops.aten.add.Tensor(add_35, mul_33);  add_35 = mul_33 = None
    mul_34 = torch.ops.aten.mul.Tensor(add_24, 1);  add_24 = None
    add_37 = torch.ops.aten.add.Tensor(add_36, mul_34);  add_36 = mul_34 = None
    mul_35 = torch.ops.aten.mul.Tensor(add_4, 1);  add_4 = None
    add_38 = torch.ops.aten.add.Tensor(add_37, mul_35);  add_37 = mul_35 = None
    mul_36 = torch.ops.aten.mul.Tensor(add_34, 1);  add_34 = None
    add_39 = torch.ops.aten.add.Tensor(add_38, mul_36);  add_38 = mul_36 = None
    add_40 = torch.ops.aten.add.Tensor(add_39, -4);  add_39 = None
    clamp_min_10 = torch.ops.aten.clamp_min.default(add_40, 0);  add_40 = None
    mul_37 = torch.ops.aten.mul.Tensor(add_29, arg7_1);  add_29 = arg7_1 = None
    mul_38 = torch.ops.aten.mul.Tensor(scatter_add, 1);  scatter_add = None
    add_41 = torch.ops.aten.add.Tensor(mul_38, 0);  mul_38 = None
    mul_39 = torch.ops.aten.mul.Tensor(scatter_add_1, 1);  scatter_add_1 = None
    add_42 = torch.ops.aten.add.Tensor(add_41, mul_39);  add_41 = mul_39 = None
    mul_40 = torch.ops.aten.mul.Tensor(mul_37, 1);  mul_37 = None
    add_43 = torch.ops.aten.add.Tensor(add_42, mul_40);  add_42 = mul_40 = None
    add_44 = torch.ops.aten.add.Tensor(add_43, 0);  add_43 = None
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(arg5_1, 0)
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(arg5_1, 1)
    lt = torch.ops.aten.lt.Tensor(unsqueeze_3, unsqueeze_4);  unsqueeze_3 = unsqueeze_4 = None
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(add_44, 2)
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(add_44, 1);  add_44 = None
    mul_41 = torch.ops.aten.mul.Tensor(unsqueeze_5, 1);  unsqueeze_5 = None
    add_45 = torch.ops.aten.add.Tensor(mul_41, 0);  mul_41 = None
    mul_42 = torch.ops.aten.mul.Tensor(unsqueeze_6, -1);  unsqueeze_6 = None
    add_46 = torch.ops.aten.add.Tensor(add_45, mul_42);  add_45 = mul_42 = None
    add_47 = torch.ops.aten.add.Tensor(add_46, 0);  add_46 = None
    mul_43 = torch.ops.aten.mul.Tensor(add_47, 1);  add_47 = None
    _to_copy_1 = torch.ops.aten._to_copy.default(lt, dtype = torch.int32);  lt = None
    add_48 = torch.ops.aten.add.Tensor(mul_43, _to_copy_1);  mul_43 = _to_copy_1 = None
    mul_44 = torch.ops.aten.mul.Tensor(add_48, 1)
    add_49 = torch.ops.aten.add.Tensor(mul_44, 0);  mul_44 = None
    clamp_min_11 = torch.ops.aten.clamp_min.default(add_49, 0);  add_49 = None
    mul_45 = torch.ops.aten.mul.Tensor(clamp_min_11, 1);  clamp_min_11 = None
    add_50 = torch.ops.aten.add.Tensor(mul_45, 0);  mul_45 = None
    mul_46 = torch.ops.aten.mul.Tensor(add_48, 1);  add_48 = None
    add_51 = torch.ops.aten.add.Tensor(mul_46, -1);  mul_46 = None
    clamp_min_12 = torch.ops.aten.clamp_min.default(add_51, 0);  add_51 = None
    mul_47 = torch.ops.aten.mul.Tensor(clamp_min_12, -1);  clamp_min_12 = None
    add_52 = torch.ops.aten.add.Tensor(add_50, mul_47);  add_50 = mul_47 = None
    add_53 = torch.ops.aten.add.Tensor(add_52, 0);  add_52 = None
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(clamp_min_10, 1)
    mul_48 = torch.ops.aten.mul.Tensor(unsqueeze_7, 1);  unsqueeze_7 = None
    add_54 = torch.ops.aten.add.Tensor(mul_48, 0);  mul_48 = None
    mul_49 = torch.ops.aten.mul.Tensor(add_53, 1);  add_53 = None
    add_55 = torch.ops.aten.add.Tensor(add_54, mul_49);  add_54 = mul_49 = None
    add_56 = torch.ops.aten.add.Tensor(add_55, -1);  add_55 = None
    clamp_min_13 = torch.ops.aten.clamp_min.default(add_56, 0);  add_56 = None
    sum_3 = torch.ops.aten.sum.dim_IntList(clamp_min_13, [-1]);  clamp_min_13 = None
    mul_50 = torch.ops.aten.mul.Tensor(sum_3, 1)
    add_57 = torch.ops.aten.add.Tensor(mul_50, 0);  mul_50 = None
    clamp_min_14 = torch.ops.aten.clamp_min.default(add_57, 0);  add_57 = None
    mul_51 = torch.ops.aten.mul.Tensor(clamp_min_14, -1);  clamp_min_14 = None
    add_58 = torch.ops.aten.add.Tensor(mul_51, 0);  mul_51 = None
    mul_52 = torch.ops.aten.mul.Tensor(sum_3, 1);  sum_3 = None
    add_59 = torch.ops.aten.add.Tensor(mul_52, -1);  mul_52 = None
    clamp_min_15 = torch.ops.aten.clamp_min.default(add_59, 0);  add_59 = None
    mul_53 = torch.ops.aten.mul.Tensor(clamp_min_15, 1);  clamp_min_15 = None
    add_60 = torch.ops.aten.add.Tensor(add_58, mul_53);  add_58 = mul_53 = None
    add_61 = torch.ops.aten.add.Tensor(add_60, 1);  add_60 = None
    mul_54 = torch.ops.aten.mul.Tensor(clamp_min_10, 1);  clamp_min_10 = None
    add_62 = torch.ops.aten.add.Tensor(mul_54, 0);  mul_54 = None
    mul_55 = torch.ops.aten.mul.Tensor(add_61, 1);  add_61 = None
    add_63 = torch.ops.aten.add.Tensor(add_62, mul_55);  add_62 = mul_55 = None
    add_64 = torch.ops.aten.add.Tensor(add_63, -1);  add_63 = None
    clamp_min_16 = torch.ops.aten.clamp_min.default(add_64, 0);  add_64 = None
    _to_copy_2 = torch.ops.aten._to_copy.default(clamp_min_16, dtype = torch.bool)
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(arg3_1, 1)
    bitwise_not = torch.ops.aten.bitwise_not.default(unsqueeze_8);  unsqueeze_8 = None
    bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(_to_copy_2, bitwise_not);  _to_copy_2 = bitwise_not = None
    sum_4 = torch.ops.aten.sum.dim_IntList(bitwise_and_1, [-1], dtype = torch.int64)
    clamp_max = torch.ops.aten.clamp_max.default(sum_4, 1);  sum_4 = None
    _to_copy_3 = torch.ops.aten._to_copy.default(clamp_min_16, dtype = torch.bool);  clamp_min_16 = None
    any_1 = torch.ops.aten.any.dim(_to_copy_3, -1);  _to_copy_3 = None
    bitwise_not_1 = torch.ops.aten.bitwise_not.default(any_1);  any_1 = None
    bitwise_or = torch.ops.aten.bitwise_or.Tensor(arg3_1, bitwise_not_1);  arg3_1 = bitwise_not_1 = None
    add_65 = torch.ops.aten.add.Tensor(arg5_1, 1);  arg5_1 = None
    mul_56 = torch.ops.aten.mul.Tensor(bitwise_and_1, add_65);  add_65 = None
    sum_5 = torch.ops.aten.sum.dim_IntList(mul_56, [-1], True);  mul_56 = None
    sub_1 = torch.ops.aten.sub.Tensor(sum_5, 1);  sum_5 = None
    scatter = torch.ops.aten.scatter.src(arg0_1, 1, unsqueeze, sub_1);  arg0_1 = unsqueeze = sub_1 = None
    add_66 = torch.ops.aten.add.Tensor(arg2_1, clamp_max);  arg2_1 = clamp_max = None
    unsqueeze_9 = torch.ops.aten.unsqueeze.default(bitwise_and_1, 2);  bitwise_and_1 = None
    unsqueeze_10 = torch.ops.aten.unsqueeze.default(arg9_1, 1);  arg9_1 = None
    mul_57 = torch.ops.aten.mul.Tensor(unsqueeze_9, unsqueeze_10);  unsqueeze_9 = unsqueeze_10 = None
    sub_2 = torch.ops.aten.sub.Tensor(arg1_1, mul_57);  arg1_1 = mul_57 = None
    return (scatter, sub_2, add_66, bitwise_or)
    