# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1):
    unsqueeze = torch.ops.aten.unsqueeze.default(arg6_1, 1);  arg6_1 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(arg0_1, 2)
    eq = torch.ops.aten.eq.Tensor(unsqueeze_1, arg7_1);  unsqueeze_1 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(arg10_1, 2);  arg10_1 = None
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
    slice_1 = torch.ops.aten.slice.Tensor(arg11_1, 1, 0, 1)
    slice_2 = torch.ops.aten.slice.Tensor(arg11_1, 1, 1, 9223372036854775807)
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
    slice_3 = torch.ops.aten.slice.Tensor(arg11_1, 1, 0, 1)
    slice_4 = torch.ops.aten.slice.Tensor(arg11_1, 1, 1, 9223372036854775807)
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
    mul_22 = torch.ops.aten.mul.Tensor(sum_2, 1);  sum_2 = None
    add_27 = torch.ops.aten.add.Tensor(mul_22, -1);  mul_22 = None
    clamp_min_7 = torch.ops.aten.clamp_min.default(add_27, 0);  add_27 = None
    mul_23 = torch.ops.aten.mul.Tensor(clamp_min_7, 1);  clamp_min_7 = None
    add_28 = torch.ops.aten.add.Tensor(add_26, mul_23);  add_26 = mul_23 = None
    add_29 = torch.ops.aten.add.Tensor(add_28, 1);  add_28 = None
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(arg13_1, 2)
    add_30 = torch.ops.aten.add.Tensor(unsqueeze_3, arg8_1);  unsqueeze_3 = None
    remainder = torch.ops.aten.remainder.Scalar(add_30, 8);  add_30 = None
    mul_24 = torch.ops.aten.mul.Tensor(arg5_1, remainder);  remainder = None
    sum_3 = torch.ops.aten.sum.dim_IntList(mul_24, [-1]);  mul_24 = None
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(arg14_1, 2)
    add_31 = torch.ops.aten.add.Tensor(unsqueeze_4, arg8_1);  unsqueeze_4 = None
    remainder_1 = torch.ops.aten.remainder.Scalar(add_31, 8);  add_31 = None
    mul_25 = torch.ops.aten.mul.Tensor(arg4_1, remainder_1);  remainder_1 = None
    sum_4 = torch.ops.aten.sum.dim_IntList(mul_25, [-1]);  mul_25 = None
    mul_26 = torch.ops.aten.mul.Tensor(arg12_1, 1);  arg12_1 = None
    add_32 = torch.ops.aten.add.Tensor(mul_26, 0);  mul_26 = None
    mul_27 = torch.ops.aten.mul.Tensor(add_14, 1);  add_14 = None
    add_33 = torch.ops.aten.add.Tensor(add_32, mul_27);  add_32 = mul_27 = None
    mul_28 = torch.ops.aten.mul.Tensor(add_24, 1);  add_24 = None
    add_34 = torch.ops.aten.add.Tensor(add_33, mul_28);  add_33 = mul_28 = None
    mul_29 = torch.ops.aten.mul.Tensor(add_4, 1);  add_4 = None
    add_35 = torch.ops.aten.add.Tensor(add_34, mul_29);  add_34 = mul_29 = None
    add_36 = torch.ops.aten.add.Tensor(add_35, 1);  add_35 = None
    add_37 = torch.ops.aten.add.Tensor(add_36, -4);  add_36 = None
    clamp_min_8 = torch.ops.aten.clamp_min.default(add_37, 0);  add_37 = None
    mul_30 = torch.ops.aten.mul.Tensor(add_29, arg9_1);  add_29 = arg9_1 = None
    mul_31 = torch.ops.aten.mul.Tensor(sum_3, 1);  sum_3 = None
    add_38 = torch.ops.aten.add.Tensor(mul_31, 0);  mul_31 = None
    mul_32 = torch.ops.aten.mul.Tensor(sum_4, 1);  sum_4 = None
    add_39 = torch.ops.aten.add.Tensor(add_38, mul_32);  add_38 = mul_32 = None
    mul_33 = torch.ops.aten.mul.Tensor(mul_30, 1);  mul_30 = None
    add_40 = torch.ops.aten.add.Tensor(add_39, mul_33);  add_39 = mul_33 = None
    add_41 = torch.ops.aten.add.Tensor(add_40, 0);  add_40 = None
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(arg7_1, 0)
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(arg7_1, 1)
    lt = torch.ops.aten.lt.Tensor(unsqueeze_5, unsqueeze_6);  unsqueeze_5 = unsqueeze_6 = None
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(add_41, 2)
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(add_41, 1);  add_41 = None
    mul_34 = torch.ops.aten.mul.Tensor(unsqueeze_7, 1);  unsqueeze_7 = None
    add_42 = torch.ops.aten.add.Tensor(mul_34, 0);  mul_34 = None
    mul_35 = torch.ops.aten.mul.Tensor(unsqueeze_8, -1);  unsqueeze_8 = None
    add_43 = torch.ops.aten.add.Tensor(add_42, mul_35);  add_42 = mul_35 = None
    add_44 = torch.ops.aten.add.Tensor(add_43, 0);  add_43 = None
    mul_36 = torch.ops.aten.mul.Tensor(add_44, 1);  add_44 = None
    _to_copy = torch.ops.aten._to_copy.default(lt, dtype = torch.int32);  lt = None
    add_45 = torch.ops.aten.add.Tensor(mul_36, _to_copy);  mul_36 = _to_copy = None
    mul_37 = torch.ops.aten.mul.Tensor(add_45, 1)
    add_46 = torch.ops.aten.add.Tensor(mul_37, 0);  mul_37 = None
    clamp_min_9 = torch.ops.aten.clamp_min.default(add_46, 0);  add_46 = None
    mul_38 = torch.ops.aten.mul.Tensor(clamp_min_9, 1);  clamp_min_9 = None
    add_47 = torch.ops.aten.add.Tensor(mul_38, 0);  mul_38 = None
    mul_39 = torch.ops.aten.mul.Tensor(add_45, 1);  add_45 = None
    add_48 = torch.ops.aten.add.Tensor(mul_39, -1);  mul_39 = None
    clamp_min_10 = torch.ops.aten.clamp_min.default(add_48, 0);  add_48 = None
    mul_40 = torch.ops.aten.mul.Tensor(clamp_min_10, -1);  clamp_min_10 = None
    add_49 = torch.ops.aten.add.Tensor(add_47, mul_40);  add_47 = mul_40 = None
    add_50 = torch.ops.aten.add.Tensor(add_49, 0);  add_49 = None
    unsqueeze_9 = torch.ops.aten.unsqueeze.default(clamp_min_8, 1)
    mul_41 = torch.ops.aten.mul.Tensor(unsqueeze_9, 1);  unsqueeze_9 = None
    add_51 = torch.ops.aten.add.Tensor(mul_41, 0);  mul_41 = None
    mul_42 = torch.ops.aten.mul.Tensor(add_50, 1);  add_50 = None
    add_52 = torch.ops.aten.add.Tensor(add_51, mul_42);  add_51 = mul_42 = None
    add_53 = torch.ops.aten.add.Tensor(add_52, -1);  add_52 = None
    clamp_min_11 = torch.ops.aten.clamp_min.default(add_53, 0);  add_53 = None
    sum_5 = torch.ops.aten.sum.dim_IntList(clamp_min_11, [-1]);  clamp_min_11 = None
    mul_43 = torch.ops.aten.mul.Tensor(sum_5, 1)
    add_54 = torch.ops.aten.add.Tensor(mul_43, 0);  mul_43 = None
    clamp_min_12 = torch.ops.aten.clamp_min.default(add_54, 0);  add_54 = None
    mul_44 = torch.ops.aten.mul.Tensor(clamp_min_12, -1);  clamp_min_12 = None
    add_55 = torch.ops.aten.add.Tensor(mul_44, 0);  mul_44 = None
    mul_45 = torch.ops.aten.mul.Tensor(sum_5, 1);  sum_5 = None
    add_56 = torch.ops.aten.add.Tensor(mul_45, -1);  mul_45 = None
    clamp_min_13 = torch.ops.aten.clamp_min.default(add_56, 0);  add_56 = None
    mul_46 = torch.ops.aten.mul.Tensor(clamp_min_13, 1);  clamp_min_13 = None
    add_57 = torch.ops.aten.add.Tensor(add_55, mul_46);  add_55 = mul_46 = None
    add_58 = torch.ops.aten.add.Tensor(add_57, 1);  add_57 = None
    mul_47 = torch.ops.aten.mul.Tensor(clamp_min_8, 1);  clamp_min_8 = None
    add_59 = torch.ops.aten.add.Tensor(mul_47, 0);  mul_47 = None
    mul_48 = torch.ops.aten.mul.Tensor(add_58, 1);  add_58 = None
    add_60 = torch.ops.aten.add.Tensor(add_59, mul_48);  add_59 = mul_48 = None
    add_61 = torch.ops.aten.add.Tensor(add_60, -1);  add_60 = None
    clamp_min_14 = torch.ops.aten.clamp_min.default(add_61, 0);  add_61 = None
    _to_copy_1 = torch.ops.aten._to_copy.default(clamp_min_14, dtype = torch.bool)
    unsqueeze_10 = torch.ops.aten.unsqueeze.default(arg3_1, 1)
    bitwise_not = torch.ops.aten.bitwise_not.default(unsqueeze_10);  unsqueeze_10 = None
    bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(_to_copy_1, bitwise_not);  _to_copy_1 = bitwise_not = None
    sum_6 = torch.ops.aten.sum.dim_IntList(bitwise_and_1, [-1], dtype = torch.int64)
    clamp_max = torch.ops.aten.clamp_max.default(sum_6, 1);  sum_6 = None
    _to_copy_2 = torch.ops.aten._to_copy.default(clamp_min_14, dtype = torch.bool);  clamp_min_14 = None
    any_1 = torch.ops.aten.any.dim(_to_copy_2, -1);  _to_copy_2 = None
    bitwise_not_1 = torch.ops.aten.bitwise_not.default(any_1);  any_1 = None
    bitwise_or = torch.ops.aten.bitwise_or.Tensor(arg3_1, bitwise_not_1);  arg3_1 = bitwise_not_1 = None
    add_62 = torch.ops.aten.add.Tensor(arg7_1, 1);  arg7_1 = None
    mul_49 = torch.ops.aten.mul.Tensor(bitwise_and_1, add_62);  add_62 = None
    sum_7 = torch.ops.aten.sum.dim_IntList(mul_49, [-1], True);  mul_49 = None
    sub = torch.ops.aten.sub.Tensor(sum_7, 1);  sum_7 = None
    scatter = torch.ops.aten.scatter.src(arg0_1, 1, unsqueeze, sub);  arg0_1 = unsqueeze = sub = None
    add_63 = torch.ops.aten.add.Tensor(arg2_1, clamp_max);  arg2_1 = clamp_max = None
    unsqueeze_11 = torch.ops.aten.unsqueeze.default(bitwise_and_1, 2)
    unsqueeze_12 = torch.ops.aten.unsqueeze.default(arg11_1, 1);  arg11_1 = None
    mul_50 = torch.ops.aten.mul.Tensor(unsqueeze_11, unsqueeze_12);  unsqueeze_11 = unsqueeze_12 = None
    sub_1 = torch.ops.aten.sub.Tensor(arg1_1, mul_50);  arg1_1 = mul_50 = None
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(bitwise_and_1, 2)
    unsqueeze_14 = torch.ops.aten.unsqueeze.default(arg13_1, 2);  arg13_1 = None
    eq_1 = torch.ops.aten.eq.Tensor(unsqueeze_14, arg8_1);  unsqueeze_14 = None
    bitwise_and_2 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_13, eq_1);  unsqueeze_13 = eq_1 = None
    add_64 = torch.ops.aten.add.Tensor(arg4_1, bitwise_and_2);  arg4_1 = bitwise_and_2 = None
    unsqueeze_15 = torch.ops.aten.unsqueeze.default(bitwise_and_1, 2);  bitwise_and_1 = None
    unsqueeze_16 = torch.ops.aten.unsqueeze.default(arg14_1, 2);  arg14_1 = None
    eq_2 = torch.ops.aten.eq.Tensor(unsqueeze_16, arg8_1);  unsqueeze_16 = arg8_1 = None
    bitwise_and_3 = torch.ops.aten.bitwise_and.Tensor(unsqueeze_15, eq_2);  unsqueeze_15 = eq_2 = None
    add_65 = torch.ops.aten.add.Tensor(arg5_1, bitwise_and_3);  arg5_1 = bitwise_and_3 = None
    return (scatter, sub_1, add_63, bitwise_or, add_64, add_65)
    