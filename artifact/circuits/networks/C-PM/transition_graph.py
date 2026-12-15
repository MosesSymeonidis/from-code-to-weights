# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, b__tensor_constant0, b__tensor_constant1, b__tensor_constant2, b__tensor_constant3, b__tensor_constant4, b__tensor_constant5, b__tensor_constant6, b__tensor_constant7, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1):
    unbind = torch.ops.aten.unbind.int(b__tensor_constant0)
    getitem = unbind[0]
    getitem_1 = unbind[1];  unbind = None
    select = torch.ops.aten.select.int(arg9_1, 0, 0)
    slice_1 = torch.ops.aten.slice.Tensor(arg7_1, 0, 0, -1)
    select_1 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_2 = torch.ops.aten.select.int(select_1, 0, 0)
    mul = torch.ops.aten.mul.Tensor(slice_1, select_2);  slice_1 = select_2 = None
    select_3 = torch.ops.aten.select.int(select_1, 0, 1)
    mul_1 = torch.ops.aten.mul.Tensor(select, select_3);  select_3 = None
    add = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
    select_4 = torch.ops.aten.select.int(select_1, 0, 2);  select_1 = None
    add_1 = torch.ops.aten.add.Tensor(add, select_4);  add = select_4 = None
    relu = torch.ops.aten.relu.default(add_1);  add_1 = None
    unsqueeze = torch.ops.aten.unsqueeze.default(relu, 1)
    select_5 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_6 = torch.ops.aten.select.int(select_5, 0, 0)
    mul_2 = torch.ops.aten.mul.Tensor(arg0_1, select_6);  select_6 = None
    select_7 = torch.ops.aten.select.int(select_5, 0, 1)
    mul_3 = torch.ops.aten.mul.Tensor(unsqueeze, select_7);  unsqueeze = select_7 = None
    add_2 = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
    select_8 = torch.ops.aten.select.int(select_5, 0, 2);  select_5 = None
    add_3 = torch.ops.aten.add.Tensor(add_2, select_8);  add_2 = select_8 = None
    relu_1 = torch.ops.aten.relu.default(add_3);  add_3 = None
    permute = torch.ops.aten.permute.default(relu_1, [1, 0]);  relu_1 = None
    mv = torch.ops.aten.mv.default(permute, b__tensor_constant2);  permute = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(mv, 1);  mv = None
    select_9 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_10 = torch.ops.aten.select.int(select_9, 0, 0)
    mul_4 = torch.ops.aten.mul.Tensor(arg8_1, select_10);  select_10 = None
    select_11 = torch.ops.aten.select.int(select_9, 0, 1)
    mul_5 = torch.ops.aten.mul.Tensor(unsqueeze_1, select_11);  unsqueeze_1 = select_11 = None
    add_4 = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
    select_12 = torch.ops.aten.select.int(select_9, 0, 2);  select_9 = None
    add_5 = torch.ops.aten.add.Tensor(add_4, select_12);  add_4 = select_12 = None
    relu_2 = torch.ops.aten.relu.default(add_5);  add_5 = None
    permute_1 = torch.ops.aten.permute.default(relu_2, [1, 0]);  relu_2 = None
    mv_1 = torch.ops.aten.mv.default(permute_1, b__tensor_constant2);  permute_1 = None
    select_13 = torch.ops.aten.select.int(b__tensor_constant3, 1, 0)
    select_14 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_15 = torch.ops.aten.select.int(select_14, 0, 0);  select_14 = None
    mul_6 = torch.ops.aten.mul.Tensor(mv_1, select_15);  select_15 = None
    select_16 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    select_17 = torch.ops.aten.select.int(select_16, 0, 0);  select_16 = None
    add_6 = torch.ops.aten.add.Tensor(mul_6, select_17);  mul_6 = select_17 = None
    relu_3 = torch.ops.aten.relu.default(add_6);  add_6 = None
    select_18 = torch.ops.aten.select.int(select_13, 0, 0)
    mul_7 = torch.ops.aten.mul.Tensor(relu_3, select_18);  relu_3 = select_18 = None
    select_19 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_20 = torch.ops.aten.select.int(select_19, 0, 1);  select_19 = None
    mul_8 = torch.ops.aten.mul.Tensor(mv_1, select_20);  mv_1 = select_20 = None
    select_21 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    select_22 = torch.ops.aten.select.int(select_21, 0, 1);  select_21 = None
    add_7 = torch.ops.aten.add.Tensor(mul_8, select_22);  mul_8 = select_22 = None
    relu_4 = torch.ops.aten.relu.default(add_7);  add_7 = None
    select_23 = torch.ops.aten.select.int(select_13, 0, 1)
    mul_9 = torch.ops.aten.mul.Tensor(relu_4, select_23);  relu_4 = select_23 = None
    add_8 = torch.ops.aten.add.Tensor(mul_7, mul_9);  mul_7 = mul_9 = None
    select_24 = torch.ops.aten.select.int(select_13, 0, 2);  select_13 = None
    add_9 = torch.ops.aten.add.Tensor(add_8, select_24);  add_8 = select_24 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(relu, 1)
    select_25 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_26 = torch.ops.aten.select.int(select_25, 0, 0)
    mul_10 = torch.ops.aten.mul.Tensor(arg3_1, select_26);  select_26 = None
    select_27 = torch.ops.aten.select.int(select_25, 0, 1)
    mul_11 = torch.ops.aten.mul.Tensor(unsqueeze_2, select_27);  unsqueeze_2 = select_27 = None
    add_10 = torch.ops.aten.add.Tensor(mul_10, mul_11);  mul_10 = mul_11 = None
    select_28 = torch.ops.aten.select.int(select_25, 0, 2);  select_25 = None
    add_11 = torch.ops.aten.add.Tensor(add_10, select_28);  add_10 = select_28 = None
    relu_5 = torch.ops.aten.relu.default(add_11);  add_11 = None
    permute_2 = torch.ops.aten.permute.default(relu_5, [1, 0]);  relu_5 = None
    mv_2 = torch.ops.aten.mv.default(permute_2, b__tensor_constant2);  permute_2 = None
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(relu, 1)
    select_29 = torch.ops.aten.select.int(b__tensor_constant5, 1, 0)
    select_30 = torch.ops.aten.select.int(select_29, 0, 0)
    mul_12 = torch.ops.aten.mul.Tensor(arg1_1, select_30);  select_30 = None
    select_31 = torch.ops.aten.select.int(select_29, 0, 1)
    mul_13 = torch.ops.aten.mul.Tensor(unsqueeze_3, select_31);  unsqueeze_3 = select_31 = None
    add_12 = torch.ops.aten.add.Tensor(mul_12, mul_13);  mul_12 = mul_13 = None
    select_32 = torch.ops.aten.select.int(select_29, 0, 2);  select_29 = None
    add_13 = torch.ops.aten.add.Tensor(add_12, select_32);  add_12 = select_32 = None
    relu_6 = torch.ops.aten.relu.default(add_13);  add_13 = None
    permute_3 = torch.ops.aten.permute.default(relu_6, [1, 0]);  relu_6 = None
    mv_3 = torch.ops.aten.mv.default(permute_3, b__tensor_constant2);  permute_3 = None
    sub = torch.ops.aten.sub.Tensor(mv_3, arg2_1)
    select_33 = torch.ops.aten.select.int(b__tensor_constant3, 1, 0)
    select_34 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_35 = torch.ops.aten.select.int(select_34, 0, 0);  select_34 = None
    mul_14 = torch.ops.aten.mul.Tensor(sub, select_35);  select_35 = None
    select_36 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    select_37 = torch.ops.aten.select.int(select_36, 0, 0);  select_36 = None
    add_14 = torch.ops.aten.add.Tensor(mul_14, select_37);  mul_14 = select_37 = None
    relu_7 = torch.ops.aten.relu.default(add_14);  add_14 = None
    select_38 = torch.ops.aten.select.int(select_33, 0, 0)
    mul_15 = torch.ops.aten.mul.Tensor(relu_7, select_38);  relu_7 = select_38 = None
    select_39 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_40 = torch.ops.aten.select.int(select_39, 0, 1);  select_39 = None
    mul_16 = torch.ops.aten.mul.Tensor(sub, select_40);  sub = select_40 = None
    select_41 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    select_42 = torch.ops.aten.select.int(select_41, 0, 1);  select_41 = None
    add_15 = torch.ops.aten.add.Tensor(mul_16, select_42);  mul_16 = select_42 = None
    relu_8 = torch.ops.aten.relu.default(add_15);  add_15 = None
    select_43 = torch.ops.aten.select.int(select_33, 0, 1)
    mul_17 = torch.ops.aten.mul.Tensor(relu_8, select_43);  relu_8 = select_43 = None
    add_16 = torch.ops.aten.add.Tensor(mul_15, mul_17);  mul_15 = mul_17 = None
    select_44 = torch.ops.aten.select.int(select_33, 0, 2);  select_33 = None
    add_17 = torch.ops.aten.add.Tensor(add_16, select_44);  add_16 = select_44 = None
    select_45 = torch.ops.aten.select.int(add_17, 1, 0)
    add_18 = torch.ops.aten.add.Tensor(add_9, select_45);  add_9 = select_45 = None
    select_46 = torch.ops.aten.select.int(add_17, 1, 1);  add_17 = None
    add_19 = torch.ops.aten.add.Tensor(add_18, select_46);  add_18 = select_46 = None
    expand = torch.ops.aten.expand.default(getitem, [32]);  getitem = expand = None
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(relu, 1)
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(arg8_1, 0)
    add_20 = torch.ops.aten.add.Tensor(unsqueeze_5, unsqueeze_6);  unsqueeze_5 = unsqueeze_6 = None
    sub_1 = torch.ops.aten.sub.Tensor(add_20, getitem_1);  add_20 = None
    relu_9 = torch.ops.aten.relu.default(sub_1);  sub_1 = None
    slice_2 = torch.ops.aten.slice.Tensor(arg4_1, 3, 2, 4)
    slice_3 = torch.ops.aten.slice.Tensor(arg4_1, 3, 0, 2)
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(relu_9, 3)
    add_21 = torch.ops.aten.add.Tensor(unsqueeze_7, slice_2);  unsqueeze_7 = None
    sub_2 = torch.ops.aten.sub.Tensor(add_21, getitem_1);  add_21 = None
    relu_10 = torch.ops.aten.relu.default(sub_2);  sub_2 = None
    select_47 = torch.ops.aten.select.int(b__tensor_constant6, 1, 0);  b__tensor_constant6 = None
    select_48 = torch.ops.aten.select.int(select_47, 0, 0)
    mul_18 = torch.ops.aten.mul.Tensor(slice_3, select_48);  slice_3 = select_48 = None
    select_49 = torch.ops.aten.select.int(select_47, 0, 1)
    mul_19 = torch.ops.aten.mul.Tensor(relu_10, select_49);  relu_10 = select_49 = None
    add_22 = torch.ops.aten.add.Tensor(mul_18, mul_19);  mul_18 = mul_19 = None
    select_50 = torch.ops.aten.select.int(select_47, 0, 2);  select_47 = None
    add_23 = torch.ops.aten.add.Tensor(add_22, select_50);  add_22 = select_50 = None
    relu_11 = torch.ops.aten.relu.default(add_23);  add_23 = None
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(relu_9, 3);  relu_9 = None
    sub_3 = torch.ops.aten.sub.Tensor(unsqueeze_8, slice_2);  unsqueeze_8 = slice_2 = None
    relu_12 = torch.ops.aten.relu.default(sub_3);  sub_3 = None
    permute_4 = torch.ops.aten.permute.default(relu_11, [1, 2, 3, 0]);  relu_11 = None
    view = torch.ops.aten.view.default(permute_4, [2048, 32]);  permute_4 = None
    mv_4 = torch.ops.aten.mv.default(view, b__tensor_constant2);  view = None
    _unsafe_view = torch.ops.aten._unsafe_view.default(mv_4, [32, 32, 2]);  mv_4 = None
    permute_5 = torch.ops.aten.permute.default(_unsafe_view, [1, 2, 0]);  _unsafe_view = None
    view_1 = torch.ops.aten.view.default(permute_5, [64, 32]);  permute_5 = None
    mv_5 = torch.ops.aten.mv.default(view_1, b__tensor_constant2);  view_1 = None
    _unsafe_view_1 = torch.ops.aten._unsafe_view.default(mv_5, [32, 2]);  mv_5 = None
    permute_6 = torch.ops.aten.permute.default(relu_12, [1, 2, 3, 0]);  relu_12 = None
    view_2 = torch.ops.aten.view.default(permute_6, [2048, 32]);  permute_6 = None
    mv_6 = torch.ops.aten.mv.default(view_2, b__tensor_constant2);  view_2 = None
    _unsafe_view_2 = torch.ops.aten._unsafe_view.default(mv_6, [32, 32, 2]);  mv_6 = None
    permute_7 = torch.ops.aten.permute.default(_unsafe_view_2, [1, 2, 0]);  _unsafe_view_2 = None
    view_3 = torch.ops.aten.view.default(permute_7, [64, 32]);  permute_7 = None
    mv_7 = torch.ops.aten.mv.default(view_3, b__tensor_constant2);  view_3 = None
    _unsafe_view_3 = torch.ops.aten._unsafe_view.default(mv_7, [32, 2]);  mv_7 = None
    permute_8 = torch.ops.aten.permute.default(_unsafe_view_1, [1, 0]);  _unsafe_view_1 = None
    unbind_1 = torch.ops.aten.unbind.int(permute_8);  permute_8 = None
    getitem_2 = unbind_1[0]
    getitem_3 = unbind_1[1];  unbind_1 = None
    select_51 = torch.ops.aten.select.int(_unsafe_view_3, 1, 0)
    select_52 = torch.ops.aten.select.int(_unsafe_view_3, 1, 1);  _unsafe_view_3 = None
    add_24 = torch.ops.aten.add.Tensor(select_51, select_52);  select_51 = select_52 = None
    permute_9 = torch.ops.aten.permute.default(arg8_1, [1, 0])
    mv_8 = torch.ops.aten.mv.default(permute_9, b__tensor_constant2);  permute_9 = None
    sub_4 = torch.ops.aten.sub.Tensor(getitem_1, mv_8);  mv_8 = None
    relu_13 = torch.ops.aten.relu.default(sub_4);  sub_4 = None
    select_53 = torch.ops.aten.select.int(b__tensor_constant5, 1, 0)
    select_54 = torch.ops.aten.select.int(select_53, 0, 0)
    mul_20 = torch.ops.aten.mul.Tensor(arg5_1, select_54);  select_54 = None
    select_55 = torch.ops.aten.select.int(select_53, 0, 1)
    mul_21 = torch.ops.aten.mul.Tensor(relu_13, select_55);  relu_13 = select_55 = None
    add_25 = torch.ops.aten.add.Tensor(mul_20, mul_21);  mul_20 = mul_21 = None
    select_56 = torch.ops.aten.select.int(select_53, 0, 2);  select_53 = None
    add_26 = torch.ops.aten.add.Tensor(add_25, select_56);  add_25 = select_56 = None
    relu_14 = torch.ops.aten.relu.default(add_26);  add_26 = None
    add_27 = torch.ops.aten.add.Tensor(getitem_2, getitem_3)
    add_28 = torch.ops.aten.add.Tensor(add_27, relu_14);  add_27 = relu_14 = None
    add_29 = torch.ops.aten.add.Tensor(add_19, add_24);  add_19 = None
    add_30 = torch.ops.aten.add.Tensor(add_29, getitem_1);  add_29 = None
    sub_5 = torch.ops.aten.sub.Tensor(add_30, mv_2);  add_30 = mv_2 = None
    select_57 = torch.ops.aten.select.int(b__tensor_constant3, 1, 0)
    select_58 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_59 = torch.ops.aten.select.int(select_58, 0, 0);  select_58 = None
    mul_22 = torch.ops.aten.mul.Tensor(sub_5, select_59);  select_59 = None
    select_60 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    select_61 = torch.ops.aten.select.int(select_60, 0, 0);  select_60 = None
    add_31 = torch.ops.aten.add.Tensor(mul_22, select_61);  mul_22 = select_61 = None
    relu_15 = torch.ops.aten.relu.default(add_31);  add_31 = None
    select_62 = torch.ops.aten.select.int(select_57, 0, 0)
    mul_23 = torch.ops.aten.mul.Tensor(relu_15, select_62);  relu_15 = select_62 = None
    select_63 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_64 = torch.ops.aten.select.int(select_63, 0, 1);  select_63 = None
    mul_24 = torch.ops.aten.mul.Tensor(sub_5, select_64);  sub_5 = select_64 = None
    select_65 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    select_66 = torch.ops.aten.select.int(select_65, 0, 1);  select_65 = None
    add_32 = torch.ops.aten.add.Tensor(mul_24, select_66);  mul_24 = select_66 = None
    relu_16 = torch.ops.aten.relu.default(add_32);  add_32 = None
    select_67 = torch.ops.aten.select.int(select_57, 0, 1)
    mul_25 = torch.ops.aten.mul.Tensor(relu_16, select_67);  relu_16 = select_67 = None
    add_33 = torch.ops.aten.add.Tensor(mul_23, mul_25);  mul_23 = mul_25 = None
    select_68 = torch.ops.aten.select.int(select_57, 0, 2);  select_57 = None
    add_34 = torch.ops.aten.add.Tensor(add_33, select_68);  add_33 = select_68 = None
    sub_6 = torch.ops.aten.sub.Tensor(getitem_1, add_34);  getitem_1 = None
    unbind_2 = torch.ops.aten.unbind.int(b__tensor_constant0);  b__tensor_constant0 = None
    getitem_4 = unbind_2[0];  getitem_4 = None
    getitem_5 = unbind_2[1];  unbind_2 = None
    unsqueeze_9 = torch.ops.aten.unsqueeze.default(add_28, 1)
    unsqueeze_10 = torch.ops.aten.unsqueeze.default(add_28, 0)
    sub_7 = torch.ops.aten.sub.Tensor(unsqueeze_9, unsqueeze_10);  unsqueeze_9 = unsqueeze_10 = None
    add_35 = torch.ops.aten.add.Tensor(sub_7, b__tensor_constant7);  sub_7 = b__tensor_constant7 = None
    select_69 = torch.ops.aten.select.int(b__tensor_constant3, 1, 0);  b__tensor_constant3 = None
    select_70 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_71 = torch.ops.aten.select.int(select_70, 0, 0);  select_70 = None
    mul_26 = torch.ops.aten.mul.Tensor(add_35, select_71);  select_71 = None
    select_72 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    select_73 = torch.ops.aten.select.int(select_72, 0, 0);  select_72 = None
    add_36 = torch.ops.aten.add.Tensor(mul_26, select_73);  mul_26 = select_73 = None
    relu_17 = torch.ops.aten.relu.default(add_36);  add_36 = None
    select_74 = torch.ops.aten.select.int(select_69, 0, 0)
    mul_27 = torch.ops.aten.mul.Tensor(relu_17, select_74);  relu_17 = select_74 = None
    select_75 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    select_76 = torch.ops.aten.select.int(select_75, 0, 1);  select_75 = None
    mul_28 = torch.ops.aten.mul.Tensor(add_35, select_76);  add_35 = select_76 = None
    select_77 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1);  b__tensor_constant4 = None
    select_78 = torch.ops.aten.select.int(select_77, 0, 1);  select_77 = None
    add_37 = torch.ops.aten.add.Tensor(mul_28, select_78);  mul_28 = select_78 = None
    relu_18 = torch.ops.aten.relu.default(add_37);  add_37 = None
    select_79 = torch.ops.aten.select.int(select_69, 0, 1)
    mul_29 = torch.ops.aten.mul.Tensor(relu_18, select_79);  relu_18 = select_79 = None
    add_38 = torch.ops.aten.add.Tensor(mul_27, mul_29);  mul_27 = mul_29 = None
    select_80 = torch.ops.aten.select.int(select_69, 0, 2);  select_69 = None
    add_39 = torch.ops.aten.add.Tensor(add_38, select_80);  add_38 = select_80 = None
    unsqueeze_11 = torch.ops.aten.unsqueeze.default(sub_6, 0)
    select_81 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_82 = torch.ops.aten.select.int(select_81, 0, 0)
    mul_30 = torch.ops.aten.mul.Tensor(add_39, select_82);  add_39 = select_82 = None
    select_83 = torch.ops.aten.select.int(select_81, 0, 1)
    mul_31 = torch.ops.aten.mul.Tensor(unsqueeze_11, select_83);  unsqueeze_11 = select_83 = None
    add_40 = torch.ops.aten.add.Tensor(mul_30, mul_31);  mul_30 = mul_31 = None
    select_84 = torch.ops.aten.select.int(select_81, 0, 2);  select_81 = None
    add_41 = torch.ops.aten.add.Tensor(add_40, select_84);  add_40 = select_84 = None
    relu_19 = torch.ops.aten.relu.default(add_41);  add_41 = None
    permute_10 = torch.ops.aten.permute.default(relu_19, [0, 1]);  relu_19 = None
    mv_9 = torch.ops.aten.mv.default(permute_10, b__tensor_constant2);  permute_10 = None
    sub_8 = torch.ops.aten.sub.Tensor(getitem_5, mv_9);  getitem_5 = mv_9 = None
    relu_20 = torch.ops.aten.relu.default(sub_8);  sub_8 = None
    select_85 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_86 = torch.ops.aten.select.int(select_85, 0, 0)
    mul_32 = torch.ops.aten.mul.Tensor(relu_20, select_86);  relu_20 = select_86 = None
    select_87 = torch.ops.aten.select.int(select_85, 0, 1)
    mul_33 = torch.ops.aten.mul.Tensor(sub_6, select_87);  sub_6 = select_87 = None
    add_42 = torch.ops.aten.add.Tensor(mul_32, mul_33);  mul_32 = mul_33 = None
    select_88 = torch.ops.aten.select.int(select_85, 0, 2);  select_85 = None
    add_43 = torch.ops.aten.add.Tensor(add_42, select_88);  add_42 = select_88 = None
    relu_21 = torch.ops.aten.relu.default(add_43);  add_43 = None
    permute_11 = torch.ops.aten.permute.default(relu_21, [0])
    dot = torch.ops.aten.dot.default(permute_11, b__tensor_constant2);  permute_11 = None
    select_89 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_90 = torch.ops.aten.select.int(select_89, 0, 0)
    mul_34 = torch.ops.aten.mul.Tensor(arg6_1, select_90);  select_90 = None
    select_91 = torch.ops.aten.select.int(select_89, 0, 1)
    mul_35 = torch.ops.aten.mul.Tensor(relu, select_91);  select_91 = None
    add_44 = torch.ops.aten.add.Tensor(mul_34, mul_35);  mul_34 = mul_35 = None
    select_92 = torch.ops.aten.select.int(select_89, 0, 2);  select_89 = None
    add_45 = torch.ops.aten.add.Tensor(add_44, select_92);  add_44 = select_92 = None
    relu_22 = torch.ops.aten.relu.default(add_45);  add_45 = None
    permute_12 = torch.ops.aten.permute.default(relu_22, [0]);  relu_22 = None
    dot_1 = torch.ops.aten.dot.default(permute_12, b__tensor_constant2);  permute_12 = b__tensor_constant2 = None
    select_93 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_94 = torch.ops.aten.select.int(select_93, 0, 0)
    mul_36 = torch.ops.aten.mul.Tensor(dot_1, select_94);  dot_1 = select_94 = None
    select_95 = torch.ops.aten.select.int(select_93, 0, 1)
    mul_37 = torch.ops.aten.mul.Tensor(dot, select_95);  select_95 = None
    add_46 = torch.ops.aten.add.Tensor(mul_36, mul_37);  mul_36 = mul_37 = None
    select_96 = torch.ops.aten.select.int(select_93, 0, 2);  select_93 = None
    add_47 = torch.ops.aten.add.Tensor(add_46, select_96);  add_46 = select_96 = None
    relu_23 = torch.ops.aten.relu.default(add_47);  add_47 = None
    unsqueeze_12 = torch.ops.aten.unsqueeze.default(relu, 1);  relu = None
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(relu_21, 0)
    select_97 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_98 = torch.ops.aten.select.int(select_97, 0, 0)
    mul_38 = torch.ops.aten.mul.Tensor(unsqueeze_12, select_98);  unsqueeze_12 = select_98 = None
    select_99 = torch.ops.aten.select.int(select_97, 0, 1)
    mul_39 = torch.ops.aten.mul.Tensor(unsqueeze_13, select_99);  unsqueeze_13 = select_99 = None
    add_48 = torch.ops.aten.add.Tensor(mul_38, mul_39);  mul_38 = mul_39 = None
    select_100 = torch.ops.aten.select.int(select_97, 0, 2);  select_97 = None
    add_49 = torch.ops.aten.add.Tensor(add_48, select_100);  add_48 = select_100 = None
    relu_24 = torch.ops.aten.relu.default(add_49);  add_49 = None
    add_50 = torch.ops.aten.add.Tensor(arg8_1, relu_24);  arg8_1 = relu_24 = None
    unsqueeze_14 = torch.ops.aten.unsqueeze.default(relu_21, 1);  relu_21 = None
    select_101 = torch.ops.aten.select.int(b__tensor_constant5, 1, 0);  b__tensor_constant5 = None
    select_102 = torch.ops.aten.select.int(select_101, 0, 0)
    mul_40 = torch.ops.aten.mul.Tensor(mv_3, select_102);  mv_3 = select_102 = None
    select_103 = torch.ops.aten.select.int(select_101, 0, 1)
    mul_41 = torch.ops.aten.mul.Tensor(unsqueeze_14, select_103);  unsqueeze_14 = select_103 = None
    add_51 = torch.ops.aten.add.Tensor(mul_40, mul_41);  mul_40 = mul_41 = None
    select_104 = torch.ops.aten.select.int(select_101, 0, 2);  select_101 = None
    add_52 = torch.ops.aten.add.Tensor(add_51, select_104);  add_51 = select_104 = None
    relu_25 = torch.ops.aten.relu.default(add_52);  add_52 = None
    sub_9 = torch.ops.aten.sub.Tensor(arg2_1, relu_25);  arg2_1 = relu_25 = None
    slice_4 = torch.ops.aten.slice.Tensor(arg7_1, 0, 0, 1)
    mul_42 = torch.ops.aten.mul.Tensor(slice_4, 0);  slice_4 = None
    slice_5 = torch.ops.aten.slice.Tensor(arg7_1, 0, 0, -1)
    cat = torch.ops.aten.cat.default([mul_42, slice_5]);  mul_42 = slice_5 = None
    select_105 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0)
    select_106 = torch.ops.aten.select.int(select_105, 0, 0)
    mul_43 = torch.ops.aten.mul.Tensor(cat, select_106);  cat = select_106 = None
    select_107 = torch.ops.aten.select.int(select_105, 0, 1)
    mul_44 = torch.ops.aten.mul.Tensor(dot, select_107);  select_107 = None
    add_53 = torch.ops.aten.add.Tensor(mul_43, mul_44);  mul_43 = mul_44 = None
    select_108 = torch.ops.aten.select.int(select_105, 0, 2);  select_105 = None
    add_54 = torch.ops.aten.add.Tensor(add_53, select_108);  add_53 = select_108 = None
    relu_26 = torch.ops.aten.relu.default(add_54);  add_54 = None
    add_55 = torch.ops.aten.add.Tensor(arg7_1, relu_26);  relu_26 = None
    select_109 = torch.ops.aten.select.int(b__tensor_constant1, 1, 0);  b__tensor_constant1 = None
    select_110 = torch.ops.aten.select.int(select_109, 0, 0)
    mul_45 = torch.ops.aten.mul.Tensor(arg7_1, select_110);  arg7_1 = select_110 = None
    select_111 = torch.ops.aten.select.int(select_109, 0, 1)
    mul_46 = torch.ops.aten.mul.Tensor(dot, select_111);  select_111 = None
    add_56 = torch.ops.aten.add.Tensor(mul_45, mul_46);  mul_45 = mul_46 = None
    select_112 = torch.ops.aten.select.int(select_109, 0, 2);  select_109 = None
    add_57 = torch.ops.aten.add.Tensor(add_56, select_112);  add_56 = select_112 = None
    relu_27 = torch.ops.aten.relu.default(add_57);  add_57 = None
    sub_10 = torch.ops.aten.sub.Tensor(add_55, relu_27);  add_55 = relu_27 = None
    neg = torch.ops.aten.neg.default(select)
    sub_11 = torch.ops.aten.sub.Tensor(select, dot);  select = None
    stack = torch.ops.aten.stack.default([neg, relu_23, sub_11]);  neg = sub_11 = None
    add_58 = torch.ops.aten.add.Tensor(arg9_1, stack);  arg9_1 = stack = None
    select_113 = torch.ops.aten.select.int(add_58, 0, 0)
    sub_12 = torch.ops.aten.sub.Tensor(dot, relu_23);  dot = relu_23 = None
    add_ = torch.ops.aten.add_.Tensor(select_113, sub_12);  select_113 = sub_12 = None
    select_114 = torch.ops.aten.select.int(add_58, 0, 0)
    copy_ = torch.ops.aten.copy_.default(select_114, add_);  select_114 = add_ = copy_ = None
    stack_1 = torch.ops.aten.stack.default([getitem_2, getitem_3, add_24, add_28, add_34], -1);  getitem_2 = getitem_3 = add_24 = add_28 = add_34 = None
    return (arg0_1, arg1_1, sub_9, arg3_1, arg4_1, arg5_1, arg6_1, sub_10, add_50, add_58, stack_1)
    