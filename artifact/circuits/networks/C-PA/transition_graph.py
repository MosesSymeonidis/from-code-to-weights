# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, b__tensor_constant0, b__tensor_constant1, b__tensor_constant2, b__tensor_constant3, b__tensor_constant4, b__tensor_constant5, b__tensor_constant6, b__tensor_constant7, b__tensor_constant8, b__tensor_constant9, b__tensor_constant10, b__tensor_constant11, b__tensor_constant12, b__tensor_constant13, b__tensor_constant14, b__tensor_constant15, b__tensor_constant16, b__tensor_constant17, b__tensor_constant18, b__tensor_constant19, b__tensor_constant20, b__tensor_constant21, b__tensor_constant22, b__tensor_constant23, b__tensor_constant24, b__tensor_constant25, b__tensor_constant26, b__tensor_constant27, b__tensor_constant28, b__tensor_constant29, b__tensor_constant30, b__tensor_constant31, b__tensor_constant32, b__tensor_constant33, b__tensor_constant34, b__tensor_constant35, b__tensor_constant36, b__tensor_constant37, b__tensor_constant38, b__tensor_constant39, b__tensor_constant40, b__tensor_constant41, b__tensor_constant42, b__tensor_constant43, b__tensor_constant44, b__tensor_constant45, b__tensor_constant46, b__tensor_constant47, b__tensor_constant48, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1):
    slice_1 = torch.ops.aten.slice.Tensor(b__tensor_constant0, 0, 0, -1)
    mm = torch.ops.aten.mm.default(arg1_1, slice_1);  slice_1 = None
    select = torch.ops.aten.select.int(b__tensor_constant0, 0, -1);  b__tensor_constant0 = None
    add = torch.ops.aten.add.Tensor(mm, select);  mm = select = None
    slice_2 = torch.ops.aten.slice.Tensor(b__tensor_constant1, 0, 0, -1)
    mm_1 = torch.ops.aten.mm.default(arg3_1, slice_2);  slice_2 = None
    select_1 = torch.ops.aten.select.int(b__tensor_constant1, 0, -1);  b__tensor_constant1 = None
    add_1 = torch.ops.aten.add.Tensor(mm_1, select_1);  mm_1 = select_1 = None
    permute = torch.ops.aten.permute.default(add_1, [1, 0]);  add_1 = None
    mm_2 = torch.ops.aten.mm.default(add, permute);  add = permute = None
    slice_3 = torch.ops.aten.slice.Tensor(b__tensor_constant2, 0, 0, -1)
    mm_3 = torch.ops.aten.mm.default(arg3_1, slice_3);  slice_3 = None
    select_2 = torch.ops.aten.select.int(b__tensor_constant2, 0, -1);  b__tensor_constant2 = None
    add_2 = torch.ops.aten.add.Tensor(mm_3, select_2);  mm_3 = select_2 = None
    argmax = torch.ops.aten.argmax.default(mm_2, 1);  mm_2 = None
    index_select = torch.ops.aten.index_select.default(add_2, 0, argmax);  add_2 = argmax = None
    slice_4 = torch.ops.aten.slice.Tensor(b__tensor_constant3, 0, 0, -1)
    mm_4 = torch.ops.aten.mm.default(arg1_1, slice_4);  slice_4 = None
    select_3 = torch.ops.aten.select.int(b__tensor_constant3, 0, -1);  b__tensor_constant3 = None
    add_3 = torch.ops.aten.add.Tensor(mm_4, select_3);  mm_4 = select_3 = None
    slice_5 = torch.ops.aten.slice.Tensor(b__tensor_constant4, 0, 0, -1)
    mm_5 = torch.ops.aten.mm.default(arg0_1, slice_5);  slice_5 = None
    select_4 = torch.ops.aten.select.int(b__tensor_constant4, 0, -1);  b__tensor_constant4 = None
    add_4 = torch.ops.aten.add.Tensor(mm_5, select_4);  mm_5 = select_4 = None
    permute_1 = torch.ops.aten.permute.default(add_4, [1, 0]);  add_4 = None
    mm_6 = torch.ops.aten.mm.default(add_3, permute_1);  add_3 = permute_1 = None
    slice_6 = torch.ops.aten.slice.Tensor(b__tensor_constant5, 0, 0, -1)
    mm_7 = torch.ops.aten.mm.default(arg0_1, slice_6);  slice_6 = None
    select_5 = torch.ops.aten.select.int(b__tensor_constant5, 0, -1);  b__tensor_constant5 = None
    add_5 = torch.ops.aten.add.Tensor(mm_7, select_5);  mm_7 = select_5 = None
    argmax_1 = torch.ops.aten.argmax.default(mm_6, 1);  mm_6 = None
    index_select_1 = torch.ops.aten.index_select.default(add_5, 0, argmax_1);  add_5 = argmax_1 = None
    select_6 = torch.ops.aten.select.int(arg1_1, 1, 0)
    select_7 = torch.ops.aten.select.int(arg1_1, 1, 2)
    unsqueeze = torch.ops.aten.unsqueeze.default(select_6, -1);  select_6 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(select_7, -1);  select_7 = None
    cat = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1, index_select, index_select_1], -1);  unsqueeze = unsqueeze_1 = index_select = None
    slice_7 = torch.ops.aten.slice.Tensor(b__tensor_constant6, 0, 0, -1)
    mm_8 = torch.ops.aten.mm.default(cat, slice_7);  cat = slice_7 = None
    select_8 = torch.ops.aten.select.int(b__tensor_constant6, 0, -1);  b__tensor_constant6 = None
    add_6 = torch.ops.aten.add.Tensor(mm_8, select_8);  mm_8 = select_8 = None
    relu = torch.ops.aten.relu.default(add_6);  add_6 = None
    select_9 = torch.ops.aten.select.int(arg1_1, 1, 2)
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(select_9, -1);  select_9 = None
    cat_1 = torch.ops.aten.cat.default([relu, unsqueeze_2], -1);  relu = unsqueeze_2 = None
    slice_8 = torch.ops.aten.slice.Tensor(b__tensor_constant7, 0, 0, -1)
    mm_9 = torch.ops.aten.mm.default(cat_1, slice_8);  cat_1 = slice_8 = None
    select_10 = torch.ops.aten.select.int(b__tensor_constant7, 0, -1);  b__tensor_constant7 = None
    add_7 = torch.ops.aten.add.Tensor(mm_9, select_10);  mm_9 = select_10 = None
    relu_1 = torch.ops.aten.relu.default(add_7);  add_7 = None
    cat_2 = torch.ops.aten.cat.default([index_select_1, relu_1], -1);  relu_1 = None
    slice_9 = torch.ops.aten.slice.Tensor(b__tensor_constant8, 0, 0, -1)
    mm_10 = torch.ops.aten.mm.default(arg2_1, slice_9);  slice_9 = None
    select_11 = torch.ops.aten.select.int(b__tensor_constant8, 0, -1);  b__tensor_constant8 = None
    add_8 = torch.ops.aten.add.Tensor(mm_10, select_11);  mm_10 = select_11 = None
    slice_10 = torch.ops.aten.slice.Tensor(b__tensor_constant9, 0, 0, -1)
    mm_11 = torch.ops.aten.mm.default(cat_2, slice_10);  slice_10 = None
    select_12 = torch.ops.aten.select.int(b__tensor_constant9, 0, -1);  b__tensor_constant9 = None
    add_9 = torch.ops.aten.add.Tensor(mm_11, select_12);  mm_11 = select_12 = None
    permute_2 = torch.ops.aten.permute.default(add_9, [1, 0]);  add_9 = None
    mm_12 = torch.ops.aten.mm.default(add_8, permute_2);  add_8 = permute_2 = None
    slice_11 = torch.ops.aten.slice.Tensor(b__tensor_constant10, 0, 0, -1)
    mm_13 = torch.ops.aten.mm.default(cat_2, slice_11);  cat_2 = slice_11 = None
    select_13 = torch.ops.aten.select.int(b__tensor_constant10, 0, -1);  b__tensor_constant10 = None
    add_10 = torch.ops.aten.add.Tensor(mm_13, select_13);  mm_13 = select_13 = None
    argmax_2 = torch.ops.aten.argmax.default(mm_12, 1);  mm_12 = None
    index_select_2 = torch.ops.aten.index_select.default(add_10, 0, argmax_2);  add_10 = argmax_2 = None
    select_14 = torch.ops.aten.select.int(arg2_1, 1, 0)
    select_15 = torch.ops.aten.select.int(index_select_2, 1, 0)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(select_14, -1);  select_14 = None
    unsqueeze_4 = torch.ops.aten.unsqueeze.default(select_15, -1);  select_15 = None
    cat_3 = torch.ops.aten.cat.default([unsqueeze_3, unsqueeze_4], -1);  unsqueeze_3 = unsqueeze_4 = None
    slice_12 = torch.ops.aten.slice.Tensor(b__tensor_constant11, 0, 0, -1)
    mm_14 = torch.ops.aten.mm.default(cat_3, slice_12);  cat_3 = slice_12 = None
    select_16 = torch.ops.aten.select.int(b__tensor_constant11, 0, -1);  b__tensor_constant11 = None
    add_11 = torch.ops.aten.add.Tensor(mm_14, select_16);  mm_14 = select_16 = None
    relu_2 = torch.ops.aten.relu.default(add_11);  add_11 = None
    select_17 = torch.ops.aten.select.int(index_select_2, 1, 1);  index_select_2 = None
    unsqueeze_5 = torch.ops.aten.unsqueeze.default(select_17, -1);  select_17 = None
    cat_4 = torch.ops.aten.cat.default([relu_2, unsqueeze_5], -1);  relu_2 = unsqueeze_5 = None
    slice_13 = torch.ops.aten.slice.Tensor(b__tensor_constant12, 0, 0, -1)
    mm_15 = torch.ops.aten.mm.default(cat_4, slice_13);  cat_4 = slice_13 = None
    select_18 = torch.ops.aten.select.int(b__tensor_constant12, 0, -1);  b__tensor_constant12 = None
    add_12 = torch.ops.aten.add.Tensor(mm_15, select_18);  mm_15 = select_18 = None
    relu_3 = torch.ops.aten.relu.default(add_12);  add_12 = None
    slice_14 = torch.ops.aten.slice.Tensor(b__tensor_constant13, 0, 0, -1)
    mm_16 = torch.ops.aten.mm.default(arg3_1, slice_14);  slice_14 = None
    select_19 = torch.ops.aten.select.int(b__tensor_constant13, 0, -1);  b__tensor_constant13 = None
    add_13 = torch.ops.aten.add.Tensor(mm_16, select_19);  mm_16 = select_19 = None
    slice_15 = torch.ops.aten.slice.Tensor(b__tensor_constant14, 0, 0, -1)
    mm_17 = torch.ops.aten.mm.default(arg0_1, slice_15);  slice_15 = None
    select_20 = torch.ops.aten.select.int(b__tensor_constant14, 0, -1);  b__tensor_constant14 = None
    add_14 = torch.ops.aten.add.Tensor(mm_17, select_20);  mm_17 = select_20 = None
    permute_3 = torch.ops.aten.permute.default(add_14, [1, 0]);  add_14 = None
    mm_18 = torch.ops.aten.mm.default(add_13, permute_3);  add_13 = permute_3 = None
    slice_16 = torch.ops.aten.slice.Tensor(b__tensor_constant15, 0, 0, -1)
    mm_19 = torch.ops.aten.mm.default(arg0_1, slice_16);  slice_16 = None
    select_21 = torch.ops.aten.select.int(b__tensor_constant15, 0, -1);  b__tensor_constant15 = None
    add_15 = torch.ops.aten.add.Tensor(mm_19, select_21);  mm_19 = select_21 = None
    argmax_3 = torch.ops.aten.argmax.default(mm_18, 1);  mm_18 = None
    index_select_3 = torch.ops.aten.index_select.default(add_15, 0, argmax_3);  add_15 = argmax_3 = None
    slice_17 = torch.ops.aten.slice.Tensor(arg2_1, 1, 2, 4)
    expand = torch.ops.aten.expand.default(index_select_3, [8, 2])
    cat_5 = torch.ops.aten.cat.default([slice_17, expand], -1);  slice_17 = expand = None
    slice_18 = torch.ops.aten.slice.Tensor(b__tensor_constant16, 0, 0, -1)
    mm_20 = torch.ops.aten.mm.default(cat_5, slice_18);  cat_5 = slice_18 = None
    select_22 = torch.ops.aten.select.int(b__tensor_constant16, 0, -1);  b__tensor_constant16 = None
    add_16 = torch.ops.aten.add.Tensor(mm_20, select_22);  mm_20 = select_22 = None
    relu_4 = torch.ops.aten.relu.default(add_16);  add_16 = None
    cat_6 = torch.ops.aten.cat.default([relu_4, relu_3], -1);  relu_4 = relu_3 = None
    slice_19 = torch.ops.aten.slice.Tensor(b__tensor_constant17, 0, 0, -1)
    mm_21 = torch.ops.aten.mm.default(cat_6, slice_19);  cat_6 = slice_19 = None
    select_23 = torch.ops.aten.select.int(b__tensor_constant17, 0, -1);  b__tensor_constant17 = None
    add_17 = torch.ops.aten.add.Tensor(mm_21, select_23);  mm_21 = select_23 = None
    relu_5 = torch.ops.aten.relu.default(add_17);  add_17 = None
    slice_20 = torch.ops.aten.slice.Tensor(b__tensor_constant18, 0, 0, -1)
    mm_22 = torch.ops.aten.mm.default(relu_5, slice_20);  relu_5 = slice_20 = None
    select_24 = torch.ops.aten.select.int(b__tensor_constant18, 0, -1);  b__tensor_constant18 = None
    add_18 = torch.ops.aten.add.Tensor(mm_22, select_24);  mm_22 = select_24 = None
    view = torch.ops.aten.view.default(add_18, [-1]);  add_18 = None
    select_25 = torch.ops.aten.select.int(arg1_1, 1, 0)
    select_26 = torch.ops.aten.select.int(arg3_1, 0, 0)
    select_27 = torch.ops.aten.select.int(select_26, 0, 0);  select_26 = None
    select_28 = torch.ops.aten.select.int(index_select_1, 1, 0);  index_select_1 = None
    slice_21 = torch.ops.aten.slice.Tensor(arg2_1, 1, 0, 1)
    expand_1 = torch.ops.aten.expand.default(select_25, [8, 64]);  select_25 = None
    expand_2 = torch.ops.aten.expand.default(select_27, [8, 64]);  select_27 = None
    expand_3 = torch.ops.aten.expand.default(select_28, [8, 64]);  select_28 = None
    expand_4 = torch.ops.aten.expand.default(slice_21, [8, 64]);  slice_21 = None
    stack = torch.ops.aten.stack.default([expand_1, expand_2, expand_3, expand_4], -1);  expand_1 = expand_2 = expand_3 = expand_4 = None
    slice_22 = torch.ops.aten.slice.Tensor(b__tensor_constant19, 0, 0, -1)
    view_1 = torch.ops.aten.view.default(stack, [512, 4]);  stack = None
    mm_23 = torch.ops.aten.mm.default(view_1, slice_22);  view_1 = slice_22 = None
    _unsafe_view = torch.ops.aten._unsafe_view.default(mm_23, [8, 64, 4]);  mm_23 = None
    select_29 = torch.ops.aten.select.int(b__tensor_constant19, 0, -1);  b__tensor_constant19 = None
    add_19 = torch.ops.aten.add.Tensor(_unsafe_view, select_29);  _unsafe_view = select_29 = None
    relu_6 = torch.ops.aten.relu.default(add_19);  add_19 = None
    slice_23 = torch.ops.aten.slice.Tensor(b__tensor_constant20, 0, 0, -1)
    view_2 = torch.ops.aten.view.default(relu_6, [512, 4]);  relu_6 = None
    mm_24 = torch.ops.aten.mm.default(view_2, slice_23);  view_2 = slice_23 = None
    _unsafe_view_1 = torch.ops.aten._unsafe_view.default(mm_24, [8, 64, 1]);  mm_24 = None
    select_30 = torch.ops.aten.select.int(b__tensor_constant20, 0, -1);  b__tensor_constant20 = None
    add_20 = torch.ops.aten.add.Tensor(_unsafe_view_1, select_30);  _unsafe_view_1 = select_30 = None
    relu_7 = torch.ops.aten.relu.default(add_20);  add_20 = None
    cat_7 = torch.ops.aten.cat.default([relu_7, arg4_1], -1);  relu_7 = None
    slice_24 = torch.ops.aten.slice.Tensor(b__tensor_constant21, 0, 0, -1)
    view_3 = torch.ops.aten.view.default(cat_7, [512, 5]);  cat_7 = None
    mm_25 = torch.ops.aten.mm.default(view_3, slice_24);  view_3 = slice_24 = None
    _unsafe_view_2 = torch.ops.aten._unsafe_view.default(mm_25, [8, 64, 5]);  mm_25 = None
    select_31 = torch.ops.aten.select.int(b__tensor_constant21, 0, -1);  b__tensor_constant21 = None
    add_21 = torch.ops.aten.add.Tensor(_unsafe_view_2, select_31);  _unsafe_view_2 = select_31 = None
    relu_8 = torch.ops.aten.relu.default(add_21);  add_21 = None
    slice_25 = torch.ops.aten.slice.Tensor(b__tensor_constant22, 0, 0, -1)
    mm_26 = torch.ops.aten.mm.default(arg2_1, slice_25);  slice_25 = None
    select_32 = torch.ops.aten.select.int(b__tensor_constant22, 0, -1);  b__tensor_constant22 = None
    add_22 = torch.ops.aten.add.Tensor(mm_26, select_32);  mm_26 = select_32 = None
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(add_22, 1);  add_22 = None
    slice_26 = torch.ops.aten.slice.Tensor(b__tensor_constant23, 0, 0, -1)
    view_4 = torch.ops.aten.view.default(relu_8, [512, 5])
    mm_27 = torch.ops.aten.mm.default(view_4, slice_26);  view_4 = slice_26 = None
    _unsafe_view_3 = torch.ops.aten._unsafe_view.default(mm_27, [8, 64, 1]);  mm_27 = None
    select_33 = torch.ops.aten.select.int(b__tensor_constant23, 0, -1);  b__tensor_constant23 = None
    add_23 = torch.ops.aten.add.Tensor(_unsafe_view_3, select_33);  _unsafe_view_3 = select_33 = None
    transpose = torch.ops.aten.transpose.int(add_23, -1, -2);  add_23 = None
    expand_5 = torch.ops.aten.expand.default(unsqueeze_6, [8, 1, 1]);  unsqueeze_6 = None
    view_5 = torch.ops.aten.view.default(expand_5, [8, 1, 1]);  expand_5 = None
    expand_6 = torch.ops.aten.expand.default(transpose, [8, 1, 64]);  transpose = None
    view_6 = torch.ops.aten.view.default(expand_6, [8, 1, 64]);  expand_6 = None
    bmm = torch.ops.aten.bmm.default(view_5, view_6);  view_5 = view_6 = None
    _unsafe_view_4 = torch.ops.aten._unsafe_view.default(bmm, [8, 1, 64]);  bmm = None
    slice_27 = torch.ops.aten.slice.Tensor(b__tensor_constant24, 0, 0, -1)
    view_7 = torch.ops.aten.view.default(relu_8, [512, 5]);  relu_8 = None
    mm_28 = torch.ops.aten.mm.default(view_7, slice_27);  view_7 = slice_27 = None
    _unsafe_view_5 = torch.ops.aten._unsafe_view.default(mm_28, [8, 64, 5]);  mm_28 = None
    select_34 = torch.ops.aten.select.int(b__tensor_constant24, 0, -1);  b__tensor_constant24 = None
    add_24 = torch.ops.aten.add.Tensor(_unsafe_view_5, select_34);  _unsafe_view_5 = select_34 = None
    expand_7 = torch.ops.aten.expand.default(_unsafe_view_4, [8, 1, 64]);  _unsafe_view_4 = None
    view_8 = torch.ops.aten.view.default(expand_7, [8, 1, 64]);  expand_7 = None
    expand_8 = torch.ops.aten.expand.default(add_24, [8, 64, 5]);  add_24 = None
    view_9 = torch.ops.aten.view.default(expand_8, [8, 64, 5]);  expand_8 = None
    bmm_1 = torch.ops.aten.bmm.default(view_8, view_9);  view_8 = view_9 = None
    _unsafe_view_6 = torch.ops.aten._unsafe_view.default(bmm_1, [8, 1, 5]);  bmm_1 = None
    select_35 = torch.ops.aten.select.int(_unsafe_view_6, 1, 0);  _unsafe_view_6 = None
    slice_28 = torch.ops.aten.slice.Tensor(select_35, 1, 4, 5)
    slice_29 = torch.ops.aten.slice.Tensor(b__tensor_constant25, 0, 0, -1)
    mm_29 = torch.ops.aten.mm.default(slice_28, slice_29);  slice_28 = slice_29 = None
    select_36 = torch.ops.aten.select.int(b__tensor_constant25, 0, -1);  b__tensor_constant25 = None
    add_25 = torch.ops.aten.add.Tensor(mm_29, select_36);  mm_29 = select_36 = None
    relu_9 = torch.ops.aten.relu.default(add_25);  add_25 = None
    select_37 = torch.ops.aten.select.int(arg2_1, 1, 4)
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(select_37, -1);  select_37 = None
    cat_8 = torch.ops.aten.cat.default([relu_9, unsqueeze_7], -1);  relu_9 = unsqueeze_7 = None
    slice_30 = torch.ops.aten.slice.Tensor(b__tensor_constant26, 0, 0, -1)
    mm_30 = torch.ops.aten.mm.default(cat_8, slice_30);  cat_8 = slice_30 = None
    select_38 = torch.ops.aten.select.int(b__tensor_constant26, 0, -1);  b__tensor_constant26 = None
    add_26 = torch.ops.aten.add.Tensor(mm_30, select_38);  mm_30 = select_38 = None
    relu_10 = torch.ops.aten.relu.default(add_26);  add_26 = None
    slice_31 = torch.ops.aten.slice.Tensor(select_35, 1, 0, 2)
    cat_9 = torch.ops.aten.cat.default([slice_31, relu_10], -1);  slice_31 = relu_10 = None
    slice_32 = torch.ops.aten.slice.Tensor(b__tensor_constant27, 0, 0, -1)
    mm_31 = torch.ops.aten.mm.default(cat_9, slice_32);  cat_9 = slice_32 = None
    select_39 = torch.ops.aten.select.int(b__tensor_constant27, 0, -1);  b__tensor_constant27 = None
    add_27 = torch.ops.aten.add.Tensor(mm_31, select_39);  mm_31 = select_39 = None
    unbind = torch.ops.aten.unbind.int(arg5_1)
    getitem = unbind[0]
    getitem_1 = unbind[1]
    getitem_2 = unbind[2]
    getitem_3 = unbind[3]
    getitem_4 = unbind[4]
    getitem_5 = unbind[5]
    getitem_6 = unbind[6]
    getitem_7 = unbind[7];  unbind = None
    slice_33 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_32 = torch.ops.aten.mm.default(arg3_1, slice_33);  slice_33 = None
    select_40 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1)
    add_28 = torch.ops.aten.add.Tensor(mm_32, select_40);  mm_32 = select_40 = None
    slice_34 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_33 = torch.ops.aten.mm.default(getitem, slice_34);  slice_34 = None
    select_41 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1)
    add_29 = torch.ops.aten.add.Tensor(mm_33, select_41);  mm_33 = select_41 = None
    permute_4 = torch.ops.aten.permute.default(add_29, [1, 0]);  add_29 = None
    mm_34 = torch.ops.aten.mm.default(add_28, permute_4);  add_28 = permute_4 = None
    slice_35 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_35 = torch.ops.aten.mm.default(getitem, slice_35);  getitem = slice_35 = None
    select_42 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1)
    add_30 = torch.ops.aten.add.Tensor(mm_35, select_42);  mm_35 = select_42 = None
    argmax_4 = torch.ops.aten.argmax.default(mm_34, 1);  mm_34 = None
    index_select_4 = torch.ops.aten.index_select.default(add_30, 0, argmax_4);  add_30 = argmax_4 = None
    slice_36 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_36 = torch.ops.aten.mm.default(arg3_1, slice_36);  slice_36 = None
    select_43 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1)
    add_31 = torch.ops.aten.add.Tensor(mm_36, select_43);  mm_36 = select_43 = None
    slice_37 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_37 = torch.ops.aten.mm.default(getitem_1, slice_37);  slice_37 = None
    select_44 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1)
    add_32 = torch.ops.aten.add.Tensor(mm_37, select_44);  mm_37 = select_44 = None
    permute_5 = torch.ops.aten.permute.default(add_32, [1, 0]);  add_32 = None
    mm_38 = torch.ops.aten.mm.default(add_31, permute_5);  add_31 = permute_5 = None
    slice_38 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_39 = torch.ops.aten.mm.default(getitem_1, slice_38);  getitem_1 = slice_38 = None
    select_45 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1)
    add_33 = torch.ops.aten.add.Tensor(mm_39, select_45);  mm_39 = select_45 = None
    argmax_5 = torch.ops.aten.argmax.default(mm_38, 1);  mm_38 = None
    index_select_5 = torch.ops.aten.index_select.default(add_33, 0, argmax_5);  add_33 = argmax_5 = None
    slice_39 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_40 = torch.ops.aten.mm.default(arg3_1, slice_39);  slice_39 = None
    select_46 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1)
    add_34 = torch.ops.aten.add.Tensor(mm_40, select_46);  mm_40 = select_46 = None
    slice_40 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_41 = torch.ops.aten.mm.default(getitem_2, slice_40);  slice_40 = None
    select_47 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1)
    add_35 = torch.ops.aten.add.Tensor(mm_41, select_47);  mm_41 = select_47 = None
    permute_6 = torch.ops.aten.permute.default(add_35, [1, 0]);  add_35 = None
    mm_42 = torch.ops.aten.mm.default(add_34, permute_6);  add_34 = permute_6 = None
    slice_41 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_43 = torch.ops.aten.mm.default(getitem_2, slice_41);  getitem_2 = slice_41 = None
    select_48 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1)
    add_36 = torch.ops.aten.add.Tensor(mm_43, select_48);  mm_43 = select_48 = None
    argmax_6 = torch.ops.aten.argmax.default(mm_42, 1);  mm_42 = None
    index_select_6 = torch.ops.aten.index_select.default(add_36, 0, argmax_6);  add_36 = argmax_6 = None
    slice_42 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_44 = torch.ops.aten.mm.default(arg3_1, slice_42);  slice_42 = None
    select_49 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1)
    add_37 = torch.ops.aten.add.Tensor(mm_44, select_49);  mm_44 = select_49 = None
    slice_43 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_45 = torch.ops.aten.mm.default(getitem_3, slice_43);  slice_43 = None
    select_50 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1)
    add_38 = torch.ops.aten.add.Tensor(mm_45, select_50);  mm_45 = select_50 = None
    permute_7 = torch.ops.aten.permute.default(add_38, [1, 0]);  add_38 = None
    mm_46 = torch.ops.aten.mm.default(add_37, permute_7);  add_37 = permute_7 = None
    slice_44 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_47 = torch.ops.aten.mm.default(getitem_3, slice_44);  getitem_3 = slice_44 = None
    select_51 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1)
    add_39 = torch.ops.aten.add.Tensor(mm_47, select_51);  mm_47 = select_51 = None
    argmax_7 = torch.ops.aten.argmax.default(mm_46, 1);  mm_46 = None
    index_select_7 = torch.ops.aten.index_select.default(add_39, 0, argmax_7);  add_39 = argmax_7 = None
    slice_45 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_48 = torch.ops.aten.mm.default(arg3_1, slice_45);  slice_45 = None
    select_52 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1)
    add_40 = torch.ops.aten.add.Tensor(mm_48, select_52);  mm_48 = select_52 = None
    slice_46 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_49 = torch.ops.aten.mm.default(getitem_4, slice_46);  slice_46 = None
    select_53 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1)
    add_41 = torch.ops.aten.add.Tensor(mm_49, select_53);  mm_49 = select_53 = None
    permute_8 = torch.ops.aten.permute.default(add_41, [1, 0]);  add_41 = None
    mm_50 = torch.ops.aten.mm.default(add_40, permute_8);  add_40 = permute_8 = None
    slice_47 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_51 = torch.ops.aten.mm.default(getitem_4, slice_47);  getitem_4 = slice_47 = None
    select_54 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1)
    add_42 = torch.ops.aten.add.Tensor(mm_51, select_54);  mm_51 = select_54 = None
    argmax_8 = torch.ops.aten.argmax.default(mm_50, 1);  mm_50 = None
    index_select_8 = torch.ops.aten.index_select.default(add_42, 0, argmax_8);  add_42 = argmax_8 = None
    slice_48 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_52 = torch.ops.aten.mm.default(arg3_1, slice_48);  slice_48 = None
    select_55 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1)
    add_43 = torch.ops.aten.add.Tensor(mm_52, select_55);  mm_52 = select_55 = None
    slice_49 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_53 = torch.ops.aten.mm.default(getitem_5, slice_49);  slice_49 = None
    select_56 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1)
    add_44 = torch.ops.aten.add.Tensor(mm_53, select_56);  mm_53 = select_56 = None
    permute_9 = torch.ops.aten.permute.default(add_44, [1, 0]);  add_44 = None
    mm_54 = torch.ops.aten.mm.default(add_43, permute_9);  add_43 = permute_9 = None
    slice_50 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_55 = torch.ops.aten.mm.default(getitem_5, slice_50);  getitem_5 = slice_50 = None
    select_57 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1)
    add_45 = torch.ops.aten.add.Tensor(mm_55, select_57);  mm_55 = select_57 = None
    argmax_9 = torch.ops.aten.argmax.default(mm_54, 1);  mm_54 = None
    index_select_9 = torch.ops.aten.index_select.default(add_45, 0, argmax_9);  add_45 = argmax_9 = None
    slice_51 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_56 = torch.ops.aten.mm.default(arg3_1, slice_51);  slice_51 = None
    select_58 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1)
    add_46 = torch.ops.aten.add.Tensor(mm_56, select_58);  mm_56 = select_58 = None
    slice_52 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_57 = torch.ops.aten.mm.default(getitem_6, slice_52);  slice_52 = None
    select_59 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1)
    add_47 = torch.ops.aten.add.Tensor(mm_57, select_59);  mm_57 = select_59 = None
    permute_10 = torch.ops.aten.permute.default(add_47, [1, 0]);  add_47 = None
    mm_58 = torch.ops.aten.mm.default(add_46, permute_10);  add_46 = permute_10 = None
    slice_53 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_59 = torch.ops.aten.mm.default(getitem_6, slice_53);  getitem_6 = slice_53 = None
    select_60 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1)
    add_48 = torch.ops.aten.add.Tensor(mm_59, select_60);  mm_59 = select_60 = None
    argmax_10 = torch.ops.aten.argmax.default(mm_58, 1);  mm_58 = None
    index_select_10 = torch.ops.aten.index_select.default(add_48, 0, argmax_10);  add_48 = argmax_10 = None
    slice_54 = torch.ops.aten.slice.Tensor(b__tensor_constant28, 0, 0, -1)
    mm_60 = torch.ops.aten.mm.default(arg3_1, slice_54);  slice_54 = None
    select_61 = torch.ops.aten.select.int(b__tensor_constant28, 0, -1);  b__tensor_constant28 = None
    add_49 = torch.ops.aten.add.Tensor(mm_60, select_61);  mm_60 = select_61 = None
    slice_55 = torch.ops.aten.slice.Tensor(b__tensor_constant29, 0, 0, -1)
    mm_61 = torch.ops.aten.mm.default(getitem_7, slice_55);  slice_55 = None
    select_62 = torch.ops.aten.select.int(b__tensor_constant29, 0, -1);  b__tensor_constant29 = None
    add_50 = torch.ops.aten.add.Tensor(mm_61, select_62);  mm_61 = select_62 = None
    permute_11 = torch.ops.aten.permute.default(add_50, [1, 0]);  add_50 = None
    mm_62 = torch.ops.aten.mm.default(add_49, permute_11);  add_49 = permute_11 = None
    slice_56 = torch.ops.aten.slice.Tensor(b__tensor_constant30, 0, 0, -1)
    mm_63 = torch.ops.aten.mm.default(getitem_7, slice_56);  getitem_7 = slice_56 = None
    select_63 = torch.ops.aten.select.int(b__tensor_constant30, 0, -1);  b__tensor_constant30 = None
    add_51 = torch.ops.aten.add.Tensor(mm_63, select_63);  mm_63 = select_63 = None
    argmax_11 = torch.ops.aten.argmax.default(mm_62, 1);  mm_62 = None
    index_select_11 = torch.ops.aten.index_select.default(add_51, 0, argmax_11);  add_51 = argmax_11 = None
    cat_10 = torch.ops.aten.cat.default([index_select_4, index_select_5, index_select_6, index_select_7, index_select_8, index_select_9, index_select_10, index_select_11]);  index_select_4 = index_select_5 = index_select_6 = index_select_7 = index_select_8 = index_select_9 = index_select_10 = index_select_11 = None
    slice_57 = torch.ops.aten.slice.Tensor(select_35, 1, 2, 4)
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(view, -1);  view = None
    cat_11 = torch.ops.aten.cat.default([unsqueeze_8, slice_57, cat_10], -1);  unsqueeze_8 = slice_57 = cat_10 = None
    slice_58 = torch.ops.aten.slice.Tensor(b__tensor_constant31, 0, 0, -1)
    mm_64 = torch.ops.aten.mm.default(cat_11, slice_58);  cat_11 = slice_58 = None
    select_64 = torch.ops.aten.select.int(b__tensor_constant31, 0, -1);  b__tensor_constant31 = None
    add_52 = torch.ops.aten.add.Tensor(mm_64, select_64);  mm_64 = select_64 = None
    relu_11 = torch.ops.aten.relu.default(add_52);  add_52 = None
    slice_59 = torch.ops.aten.slice.Tensor(b__tensor_constant32, 0, 0, -1)
    mm_65 = torch.ops.aten.mm.default(relu_11, slice_59);  relu_11 = slice_59 = None
    select_65 = torch.ops.aten.select.int(b__tensor_constant32, 0, -1);  b__tensor_constant32 = None
    add_53 = torch.ops.aten.add.Tensor(mm_65, select_65);  mm_65 = select_65 = None
    slice_60 = torch.ops.aten.slice.Tensor(arg2_1, 1, 0, 2)
    cat_12 = torch.ops.aten.cat.default([slice_60, add_53, add_27], -1);  slice_60 = None
    slice_61 = torch.ops.aten.slice.Tensor(b__tensor_constant33, 0, 0, -1)
    mm_66 = torch.ops.aten.mm.default(arg3_1, slice_61);  slice_61 = None
    select_66 = torch.ops.aten.select.int(b__tensor_constant33, 0, -1);  b__tensor_constant33 = None
    add_54 = torch.ops.aten.add.Tensor(mm_66, select_66);  mm_66 = select_66 = None
    slice_62 = torch.ops.aten.slice.Tensor(b__tensor_constant34, 0, 0, -1)
    mm_67 = torch.ops.aten.mm.default(cat_12, slice_62);  slice_62 = None
    select_67 = torch.ops.aten.select.int(b__tensor_constant34, 0, -1);  b__tensor_constant34 = None
    add_55 = torch.ops.aten.add.Tensor(mm_67, select_67);  mm_67 = select_67 = None
    permute_12 = torch.ops.aten.permute.default(add_55, [1, 0]);  add_55 = None
    mm_68 = torch.ops.aten.mm.default(add_54, permute_12);  add_54 = permute_12 = None
    slice_63 = torch.ops.aten.slice.Tensor(b__tensor_constant35, 0, 0, -1)
    mm_69 = torch.ops.aten.mm.default(cat_12, slice_63);  cat_12 = slice_63 = None
    select_68 = torch.ops.aten.select.int(b__tensor_constant35, 0, -1);  b__tensor_constant35 = None
    add_56 = torch.ops.aten.add.Tensor(mm_69, select_68);  mm_69 = select_68 = None
    argmax_12 = torch.ops.aten.argmax.default(mm_68, 1);  mm_68 = None
    index_select_12 = torch.ops.aten.index_select.default(add_56, 0, argmax_12);  add_56 = argmax_12 = None
    clone = torch.ops.aten.clone.default(arg2_1);  arg2_1 = None
    slice_64 = torch.ops.aten.slice.Tensor(select_35, 1, 0, 2)
    select_69 = torch.ops.aten.select.int(select_35, 1, 2)
    select_70 = torch.ops.aten.select.int(select_35, 1, 3);  select_35 = None
    add_57 = torch.ops.aten.add.Tensor(select_69, select_70);  select_69 = select_70 = None
    unsqueeze_9 = torch.ops.aten.unsqueeze.default(add_57, -1);  add_57 = None
    cat_13 = torch.ops.aten.cat.default([slice_64, unsqueeze_9, add_27, add_53], -1);  slice_64 = unsqueeze_9 = add_27 = add_53 = None
    slice_65 = torch.ops.aten.slice.Tensor(clone, 1, 5, 10)
    copy_ = torch.ops.aten.copy_.default(slice_65, cat_13);  slice_65 = cat_13 = copy_ = None
    slice_66 = torch.ops.aten.slice.Tensor(arg3_1, 1, 0, 3)
    cat_14 = torch.ops.aten.cat.default([slice_66, index_select_12], -1);  slice_66 = None
    slice_67 = torch.ops.aten.slice.Tensor(b__tensor_constant36, 0, 0, -1)
    mm_70 = torch.ops.aten.mm.default(cat_14, slice_67);  cat_14 = slice_67 = None
    select_71 = torch.ops.aten.select.int(b__tensor_constant36, 0, -1);  b__tensor_constant36 = None
    add_58 = torch.ops.aten.add.Tensor(mm_70, select_71);  mm_70 = select_71 = None
    relu_12 = torch.ops.aten.relu.default(add_58);  add_58 = None
    select_72 = torch.ops.aten.select.int(arg3_1, 1, 2)
    select_73 = torch.ops.aten.select.int(index_select_12, 1, 2)
    unsqueeze_10 = torch.ops.aten.unsqueeze.default(select_72, -1);  select_72 = None
    unsqueeze_11 = torch.ops.aten.unsqueeze.default(select_73, -1);  select_73 = None
    cat_15 = torch.ops.aten.cat.default([unsqueeze_10, unsqueeze_11], -1);  unsqueeze_10 = unsqueeze_11 = None
    slice_68 = torch.ops.aten.slice.Tensor(b__tensor_constant37, 0, 0, -1)
    mm_71 = torch.ops.aten.mm.default(cat_15, slice_68);  cat_15 = slice_68 = None
    select_74 = torch.ops.aten.select.int(b__tensor_constant37, 0, -1);  b__tensor_constant37 = None
    add_59 = torch.ops.aten.add.Tensor(mm_71, select_74);  mm_71 = select_74 = None
    relu_13 = torch.ops.aten.relu.default(add_59);  add_59 = None
    select_75 = torch.ops.aten.select.int(arg3_1, 1, 0)
    select_76 = torch.ops.aten.select.int(relu_12, 1, 0)
    slice_69 = torch.ops.aten.slice.Tensor(index_select_12, 1, 0, 2)
    unsqueeze_12 = torch.ops.aten.unsqueeze.default(select_75, -1);  select_75 = None
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(select_76, -1);  select_76 = None
    cat_16 = torch.ops.aten.cat.default([unsqueeze_12, unsqueeze_13, slice_69], -1);  unsqueeze_12 = unsqueeze_13 = slice_69 = None
    slice_70 = torch.ops.aten.slice.Tensor(b__tensor_constant38, 0, 0, -1)
    mm_72 = torch.ops.aten.mm.default(arg0_1, slice_70);  slice_70 = None
    select_77 = torch.ops.aten.select.int(b__tensor_constant38, 0, -1);  b__tensor_constant38 = None
    add_60 = torch.ops.aten.add.Tensor(mm_72, select_77);  mm_72 = select_77 = None
    slice_71 = torch.ops.aten.slice.Tensor(b__tensor_constant39, 0, 0, -1)
    mm_73 = torch.ops.aten.mm.default(cat_16, slice_71);  slice_71 = None
    select_78 = torch.ops.aten.select.int(b__tensor_constant39, 0, -1);  b__tensor_constant39 = None
    add_61 = torch.ops.aten.add.Tensor(mm_73, select_78);  mm_73 = select_78 = None
    permute_13 = torch.ops.aten.permute.default(add_61, [1, 0]);  add_61 = None
    mm_74 = torch.ops.aten.mm.default(add_60, permute_13);  add_60 = permute_13 = None
    slice_72 = torch.ops.aten.slice.Tensor(b__tensor_constant40, 0, 0, -1)
    mm_75 = torch.ops.aten.mm.default(cat_16, slice_72);  cat_16 = slice_72 = None
    select_79 = torch.ops.aten.select.int(b__tensor_constant40, 0, -1);  b__tensor_constant40 = None
    add_62 = torch.ops.aten.add.Tensor(mm_75, select_79);  mm_75 = select_79 = None
    argmax_13 = torch.ops.aten.argmax.default(mm_74, 1);  mm_74 = None
    index_select_13 = torch.ops.aten.index_select.default(add_62, 0, argmax_13);  add_62 = argmax_13 = None
    select_80 = torch.ops.aten.select.int(arg0_1, 1, 2)
    select_81 = torch.ops.aten.select.int(index_select_13, 1, 0)
    unsqueeze_14 = torch.ops.aten.unsqueeze.default(select_80, -1);  select_80 = None
    unsqueeze_15 = torch.ops.aten.unsqueeze.default(select_81, -1);  select_81 = None
    cat_17 = torch.ops.aten.cat.default([unsqueeze_14, unsqueeze_15], -1);  unsqueeze_14 = unsqueeze_15 = None
    slice_73 = torch.ops.aten.slice.Tensor(b__tensor_constant41, 0, 0, -1)
    mm_76 = torch.ops.aten.mm.default(cat_17, slice_73);  cat_17 = slice_73 = None
    select_82 = torch.ops.aten.select.int(b__tensor_constant41, 0, -1);  b__tensor_constant41 = None
    add_63 = torch.ops.aten.add.Tensor(mm_76, select_82);  mm_76 = select_82 = None
    relu_14 = torch.ops.aten.relu.default(add_63);  add_63 = None
    select_83 = torch.ops.aten.select.int(index_select_13, 1, 1)
    unsqueeze_16 = torch.ops.aten.unsqueeze.default(select_83, -1);  select_83 = None
    cat_18 = torch.ops.aten.cat.default([relu_14, unsqueeze_16], -1);  relu_14 = unsqueeze_16 = None
    slice_74 = torch.ops.aten.slice.Tensor(b__tensor_constant42, 0, 0, -1)
    mm_77 = torch.ops.aten.mm.default(cat_18, slice_74);  cat_18 = slice_74 = None
    select_84 = torch.ops.aten.select.int(b__tensor_constant42, 0, -1);  b__tensor_constant42 = None
    add_64 = torch.ops.aten.add.Tensor(mm_77, select_84);  mm_77 = select_84 = None
    relu_15 = torch.ops.aten.relu.default(add_64);  add_64 = None
    slice_75 = torch.ops.aten.slice.Tensor(index_select_13, 1, 2, 9223372036854775807);  index_select_13 = None
    slice_76 = torch.ops.aten.slice.Tensor(arg0_1, 1, 3, 5)
    cat_19 = torch.ops.aten.cat.default([relu_15, slice_75, slice_76], -1);  relu_15 = slice_75 = slice_76 = None
    slice_77 = torch.ops.aten.slice.Tensor(b__tensor_constant43, 0, 0, -1)
    mm_78 = torch.ops.aten.mm.default(cat_19, slice_77);  cat_19 = slice_77 = None
    select_85 = torch.ops.aten.select.int(b__tensor_constant43, 0, -1);  b__tensor_constant43 = None
    add_65 = torch.ops.aten.add.Tensor(mm_78, select_85);  mm_78 = select_85 = None
    relu_16 = torch.ops.aten.relu.default(add_65);  add_65 = None
    clone_1 = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None
    slice_78 = torch.ops.aten.slice.Tensor(clone_1, 1, 3, 5)
    slice_79 = torch.ops.aten.slice.Tensor(b__tensor_constant44, 0, 0, -1)
    mm_79 = torch.ops.aten.mm.default(relu_16, slice_79);  relu_16 = slice_79 = None
    select_86 = torch.ops.aten.select.int(b__tensor_constant44, 0, -1);  b__tensor_constant44 = None
    add_66 = torch.ops.aten.add.Tensor(mm_79, select_86);  mm_79 = select_86 = None
    add_ = torch.ops.aten.add_.Tensor(slice_78, add_66);  slice_78 = add_66 = None
    slice_80 = torch.ops.aten.slice.Tensor(clone_1, 1, 3, 5)
    copy__1 = torch.ops.aten.copy_.default(slice_80, add_);  slice_80 = add_ = copy__1 = None
    clone_2 = torch.ops.aten.clone.default(arg3_1);  arg3_1 = None
    slice_81 = torch.ops.aten.slice.Tensor(clone_2, 1, 0, 3)
    select_87 = torch.ops.aten.select.int(relu_12, 1, 0)
    select_88 = torch.ops.aten.select.int(relu_12, 1, 1)
    unsqueeze_17 = torch.ops.aten.unsqueeze.default(select_87, -1);  select_87 = None
    unsqueeze_18 = torch.ops.aten.unsqueeze.default(select_88, -1);  select_88 = None
    cat_20 = torch.ops.aten.cat.default([unsqueeze_17, relu_13, unsqueeze_18], -1);  unsqueeze_17 = relu_13 = unsqueeze_18 = None
    slice_82 = torch.ops.aten.slice.Tensor(b__tensor_constant45, 0, 0, -1)
    mm_80 = torch.ops.aten.mm.default(cat_20, slice_82);  cat_20 = slice_82 = None
    select_89 = torch.ops.aten.select.int(b__tensor_constant45, 0, -1);  b__tensor_constant45 = None
    add_67 = torch.ops.aten.add.Tensor(mm_80, select_89);  mm_80 = select_89 = None
    add__1 = torch.ops.aten.add_.Tensor(slice_81, add_67);  slice_81 = add_67 = None
    slice_83 = torch.ops.aten.slice.Tensor(clone_2, 1, 0, 3)
    copy__2 = torch.ops.aten.copy_.default(slice_83, add__1);  slice_83 = add__1 = copy__2 = None
    select_90 = torch.ops.aten.select.int(relu_12, 1, 0);  relu_12 = None
    select_91 = torch.ops.aten.select.int(clone, 1, 0);  select_91 = None
    select_92 = torch.ops.aten.select.int(clone, 1, 0)
    select_93 = torch.ops.aten.select.int(index_select_12, 0, 0);  index_select_12 = None
    select_94 = torch.ops.aten.select.int(select_93, 0, 0);  select_93 = None
    expand_9 = torch.ops.aten.expand.default(select_94, [8]);  select_94 = None
    unsqueeze_19 = torch.ops.aten.unsqueeze.default(select_92, -1);  select_92 = None
    unsqueeze_20 = torch.ops.aten.unsqueeze.default(expand_9, -1);  expand_9 = None
    cat_21 = torch.ops.aten.cat.default([unsqueeze_19, unsqueeze_20], -1);  unsqueeze_19 = unsqueeze_20 = None
    slice_84 = torch.ops.aten.slice.Tensor(b__tensor_constant46, 0, 0, -1)
    mm_81 = torch.ops.aten.mm.default(cat_21, slice_84);  cat_21 = slice_84 = None
    select_95 = torch.ops.aten.select.int(b__tensor_constant46, 0, -1);  b__tensor_constant46 = None
    add_68 = torch.ops.aten.add.Tensor(mm_81, select_95);  mm_81 = select_95 = None
    relu_17 = torch.ops.aten.relu.default(add_68);  add_68 = None
    expand_10 = torch.ops.aten.expand.default(select_90, [8]);  select_90 = None
    unsqueeze_21 = torch.ops.aten.unsqueeze.default(expand_10, -1);  expand_10 = None
    cat_22 = torch.ops.aten.cat.default([relu_17, unsqueeze_21], -1);  relu_17 = unsqueeze_21 = None
    slice_85 = torch.ops.aten.slice.Tensor(b__tensor_constant47, 0, 0, -1)
    mm_82 = torch.ops.aten.mm.default(cat_22, slice_85);  cat_22 = slice_85 = None
    select_96 = torch.ops.aten.select.int(b__tensor_constant47, 0, -1);  b__tensor_constant47 = None
    add_69 = torch.ops.aten.add.Tensor(mm_82, select_96);  mm_82 = select_96 = None
    relu_18 = torch.ops.aten.relu.default(add_69);  add_69 = None
    expand_11 = torch.ops.aten.expand.default(index_select_3, [8, 2]);  index_select_3 = None
    cat_23 = torch.ops.aten.cat.default([relu_18, expand_11], -1);  relu_18 = expand_11 = None
    slice_86 = torch.ops.aten.slice.Tensor(b__tensor_constant48, 0, 0, -1)
    mm_83 = torch.ops.aten.mm.default(cat_23, slice_86);  cat_23 = slice_86 = None
    select_97 = torch.ops.aten.select.int(b__tensor_constant48, 0, -1);  b__tensor_constant48 = None
    add_70 = torch.ops.aten.add.Tensor(mm_83, select_97);  mm_83 = select_97 = None
    relu_19 = torch.ops.aten.relu.default(add_70);  add_70 = None
    clone_3 = torch.ops.aten.clone.default(clone);  clone = None
    slice_87 = torch.ops.aten.slice.Tensor(clone_3, 1, 2, 4)
    sub_ = torch.ops.aten.sub_.Tensor(slice_87, relu_19);  slice_87 = relu_19 = None
    slice_88 = torch.ops.aten.slice.Tensor(clone_3, 1, 2, 4)
    copy__3 = torch.ops.aten.copy_.default(slice_88, sub_);  slice_88 = sub_ = copy__3 = None
    return (clone_1, arg1_1, clone_3, clone_2, arg4_1, arg5_1)
    