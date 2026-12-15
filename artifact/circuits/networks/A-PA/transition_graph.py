# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, b__tensor_constant0, b__tensor_constant1, b__tensor_constant2, b__tensor_constant3, b__tensor_constant4, b__tensor_constant5, b__tensor_constant6, b__tensor_constant7, b__tensor_constant8, b__tensor_constant9, b__tensor_constant10, b__tensor_constant11, b__tensor_constant12, b__tensor_constant13, b__tensor_constant14, b__tensor_constant15, b__tensor_constant16, b__tensor_constant17, b__tensor_constant18, b__tensor_constant19, b__tensor_constant20, b__tensor_constant21, b__tensor_constant22, b__tensor_constant23, b__tensor_constant24, b__tensor_constant25, arg0_1, arg1_1, arg2_1, arg3_1):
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
    cat_2 = torch.ops.aten.cat.default([index_select_1, relu_1], -1);  index_select_1 = relu_1 = None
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
    slice_14 = torch.ops.aten.slice.Tensor(arg2_1, 1, 0, 2)
    cat_5 = torch.ops.aten.cat.default([slice_14, relu_3], -1);  slice_14 = relu_3 = None
    slice_15 = torch.ops.aten.slice.Tensor(b__tensor_constant13, 0, 0, -1)
    mm_16 = torch.ops.aten.mm.default(arg3_1, slice_15);  slice_15 = None
    select_19 = torch.ops.aten.select.int(b__tensor_constant13, 0, -1);  b__tensor_constant13 = None
    add_13 = torch.ops.aten.add.Tensor(mm_16, select_19);  mm_16 = select_19 = None
    slice_16 = torch.ops.aten.slice.Tensor(b__tensor_constant14, 0, 0, -1)
    mm_17 = torch.ops.aten.mm.default(cat_5, slice_16);  slice_16 = None
    select_20 = torch.ops.aten.select.int(b__tensor_constant14, 0, -1);  b__tensor_constant14 = None
    add_14 = torch.ops.aten.add.Tensor(mm_17, select_20);  mm_17 = select_20 = None
    permute_3 = torch.ops.aten.permute.default(add_14, [1, 0]);  add_14 = None
    mm_18 = torch.ops.aten.mm.default(add_13, permute_3);  add_13 = permute_3 = None
    slice_17 = torch.ops.aten.slice.Tensor(b__tensor_constant15, 0, 0, -1)
    mm_19 = torch.ops.aten.mm.default(cat_5, slice_17);  cat_5 = slice_17 = None
    select_21 = torch.ops.aten.select.int(b__tensor_constant15, 0, -1);  b__tensor_constant15 = None
    add_15 = torch.ops.aten.add.Tensor(mm_19, select_21);  mm_19 = select_21 = None
    argmax_3 = torch.ops.aten.argmax.default(mm_18, 1);  mm_18 = None
    index_select_3 = torch.ops.aten.index_select.default(add_15, 0, argmax_3);  add_15 = argmax_3 = None
    slice_18 = torch.ops.aten.slice.Tensor(arg3_1, 1, 0, 3)
    cat_6 = torch.ops.aten.cat.default([slice_18, index_select_3], -1);  slice_18 = None
    slice_19 = torch.ops.aten.slice.Tensor(b__tensor_constant16, 0, 0, -1)
    mm_20 = torch.ops.aten.mm.default(cat_6, slice_19);  cat_6 = slice_19 = None
    select_22 = torch.ops.aten.select.int(b__tensor_constant16, 0, -1);  b__tensor_constant16 = None
    add_16 = torch.ops.aten.add.Tensor(mm_20, select_22);  mm_20 = select_22 = None
    relu_4 = torch.ops.aten.relu.default(add_16);  add_16 = None
    select_23 = torch.ops.aten.select.int(arg3_1, 1, 2)
    select_24 = torch.ops.aten.select.int(index_select_3, 1, 2)
    unsqueeze_6 = torch.ops.aten.unsqueeze.default(select_23, -1);  select_23 = None
    unsqueeze_7 = torch.ops.aten.unsqueeze.default(select_24, -1);  select_24 = None
    cat_7 = torch.ops.aten.cat.default([unsqueeze_6, unsqueeze_7], -1);  unsqueeze_6 = unsqueeze_7 = None
    slice_20 = torch.ops.aten.slice.Tensor(b__tensor_constant17, 0, 0, -1)
    mm_21 = torch.ops.aten.mm.default(cat_7, slice_20);  cat_7 = slice_20 = None
    select_25 = torch.ops.aten.select.int(b__tensor_constant17, 0, -1);  b__tensor_constant17 = None
    add_17 = torch.ops.aten.add.Tensor(mm_21, select_25);  mm_21 = select_25 = None
    relu_5 = torch.ops.aten.relu.default(add_17);  add_17 = None
    select_26 = torch.ops.aten.select.int(arg3_1, 1, 0)
    select_27 = torch.ops.aten.select.int(relu_4, 1, 0)
    slice_21 = torch.ops.aten.slice.Tensor(index_select_3, 1, 0, 2);  index_select_3 = None
    unsqueeze_8 = torch.ops.aten.unsqueeze.default(select_26, -1);  select_26 = None
    unsqueeze_9 = torch.ops.aten.unsqueeze.default(select_27, -1);  select_27 = None
    cat_8 = torch.ops.aten.cat.default([unsqueeze_8, unsqueeze_9, slice_21], -1);  unsqueeze_8 = unsqueeze_9 = slice_21 = None
    slice_22 = torch.ops.aten.slice.Tensor(b__tensor_constant18, 0, 0, -1)
    mm_22 = torch.ops.aten.mm.default(arg0_1, slice_22);  slice_22 = None
    select_28 = torch.ops.aten.select.int(b__tensor_constant18, 0, -1);  b__tensor_constant18 = None
    add_18 = torch.ops.aten.add.Tensor(mm_22, select_28);  mm_22 = select_28 = None
    slice_23 = torch.ops.aten.slice.Tensor(b__tensor_constant19, 0, 0, -1)
    mm_23 = torch.ops.aten.mm.default(cat_8, slice_23);  slice_23 = None
    select_29 = torch.ops.aten.select.int(b__tensor_constant19, 0, -1);  b__tensor_constant19 = None
    add_19 = torch.ops.aten.add.Tensor(mm_23, select_29);  mm_23 = select_29 = None
    permute_4 = torch.ops.aten.permute.default(add_19, [1, 0]);  add_19 = None
    mm_24 = torch.ops.aten.mm.default(add_18, permute_4);  add_18 = permute_4 = None
    slice_24 = torch.ops.aten.slice.Tensor(b__tensor_constant20, 0, 0, -1)
    mm_25 = torch.ops.aten.mm.default(cat_8, slice_24);  cat_8 = slice_24 = None
    select_30 = torch.ops.aten.select.int(b__tensor_constant20, 0, -1);  b__tensor_constant20 = None
    add_20 = torch.ops.aten.add.Tensor(mm_25, select_30);  mm_25 = select_30 = None
    argmax_4 = torch.ops.aten.argmax.default(mm_24, 1);  mm_24 = None
    index_select_4 = torch.ops.aten.index_select.default(add_20, 0, argmax_4);  add_20 = argmax_4 = None
    select_31 = torch.ops.aten.select.int(arg0_1, 1, 2)
    select_32 = torch.ops.aten.select.int(index_select_4, 1, 0)
    unsqueeze_10 = torch.ops.aten.unsqueeze.default(select_31, -1);  select_31 = None
    unsqueeze_11 = torch.ops.aten.unsqueeze.default(select_32, -1);  select_32 = None
    cat_9 = torch.ops.aten.cat.default([unsqueeze_10, unsqueeze_11], -1);  unsqueeze_10 = unsqueeze_11 = None
    slice_25 = torch.ops.aten.slice.Tensor(b__tensor_constant21, 0, 0, -1)
    mm_26 = torch.ops.aten.mm.default(cat_9, slice_25);  cat_9 = slice_25 = None
    select_33 = torch.ops.aten.select.int(b__tensor_constant21, 0, -1);  b__tensor_constant21 = None
    add_21 = torch.ops.aten.add.Tensor(mm_26, select_33);  mm_26 = select_33 = None
    relu_6 = torch.ops.aten.relu.default(add_21);  add_21 = None
    select_34 = torch.ops.aten.select.int(index_select_4, 1, 1)
    unsqueeze_12 = torch.ops.aten.unsqueeze.default(select_34, -1);  select_34 = None
    cat_10 = torch.ops.aten.cat.default([relu_6, unsqueeze_12], -1);  relu_6 = unsqueeze_12 = None
    slice_26 = torch.ops.aten.slice.Tensor(b__tensor_constant22, 0, 0, -1)
    mm_27 = torch.ops.aten.mm.default(cat_10, slice_26);  cat_10 = slice_26 = None
    select_35 = torch.ops.aten.select.int(b__tensor_constant22, 0, -1);  b__tensor_constant22 = None
    add_22 = torch.ops.aten.add.Tensor(mm_27, select_35);  mm_27 = select_35 = None
    relu_7 = torch.ops.aten.relu.default(add_22);  add_22 = None
    slice_27 = torch.ops.aten.slice.Tensor(index_select_4, 1, 2, 9223372036854775807);  index_select_4 = None
    slice_28 = torch.ops.aten.slice.Tensor(arg0_1, 1, 3, 5)
    cat_11 = torch.ops.aten.cat.default([relu_7, slice_27, slice_28], -1);  relu_7 = slice_27 = slice_28 = None
    slice_29 = torch.ops.aten.slice.Tensor(b__tensor_constant23, 0, 0, -1)
    mm_28 = torch.ops.aten.mm.default(cat_11, slice_29);  cat_11 = slice_29 = None
    select_36 = torch.ops.aten.select.int(b__tensor_constant23, 0, -1);  b__tensor_constant23 = None
    add_23 = torch.ops.aten.add.Tensor(mm_28, select_36);  mm_28 = select_36 = None
    relu_8 = torch.ops.aten.relu.default(add_23);  add_23 = None
    clone = torch.ops.aten.clone.default(arg0_1);  arg0_1 = None
    slice_30 = torch.ops.aten.slice.Tensor(clone, 1, 3, 5)
    slice_31 = torch.ops.aten.slice.Tensor(b__tensor_constant24, 0, 0, -1)
    mm_29 = torch.ops.aten.mm.default(relu_8, slice_31);  relu_8 = slice_31 = None
    select_37 = torch.ops.aten.select.int(b__tensor_constant24, 0, -1);  b__tensor_constant24 = None
    add_24 = torch.ops.aten.add.Tensor(mm_29, select_37);  mm_29 = select_37 = None
    add_ = torch.ops.aten.add_.Tensor(slice_30, add_24);  slice_30 = add_24 = None
    slice_32 = torch.ops.aten.slice.Tensor(clone, 1, 3, 5)
    copy_ = torch.ops.aten.copy_.default(slice_32, add_);  slice_32 = add_ = copy_ = None
    clone_1 = torch.ops.aten.clone.default(arg3_1);  arg3_1 = None
    slice_33 = torch.ops.aten.slice.Tensor(clone_1, 1, 0, 3)
    select_38 = torch.ops.aten.select.int(relu_4, 1, 0)
    select_39 = torch.ops.aten.select.int(relu_4, 1, 1)
    unsqueeze_13 = torch.ops.aten.unsqueeze.default(select_38, -1);  select_38 = None
    unsqueeze_14 = torch.ops.aten.unsqueeze.default(select_39, -1);  select_39 = None
    cat_12 = torch.ops.aten.cat.default([unsqueeze_13, relu_5, unsqueeze_14], -1);  unsqueeze_13 = relu_5 = unsqueeze_14 = None
    slice_34 = torch.ops.aten.slice.Tensor(b__tensor_constant25, 0, 0, -1)
    mm_30 = torch.ops.aten.mm.default(cat_12, slice_34);  cat_12 = slice_34 = None
    select_40 = torch.ops.aten.select.int(b__tensor_constant25, 0, -1);  b__tensor_constant25 = None
    add_25 = torch.ops.aten.add.Tensor(mm_30, select_40);  mm_30 = select_40 = None
    add__1 = torch.ops.aten.add_.Tensor(slice_33, add_25);  slice_33 = add_25 = None
    slice_35 = torch.ops.aten.slice.Tensor(clone_1, 1, 0, 3)
    copy__1 = torch.ops.aten.copy_.default(slice_35, add__1);  slice_35 = add__1 = copy__1 = None
    select_41 = torch.ops.aten.select.int(relu_4, 1, 0);  relu_4 = select_41 = None
    return (clone, arg1_1, arg2_1, clone_1)
    