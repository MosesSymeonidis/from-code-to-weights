# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, b__tensor_constant0, b__tensor_constant1, b__tensor_constant2, b__tensor_constant3, b__tensor_constant4, b__tensor_constant5, b__tensor_constant6, b__tensor_constant7, b__tensor_constant8, b__tensor_constant9, b__tensor_constant10, b__tensor_constant11, b__tensor_constant12, b__tensor_constant13, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1):
    permute = torch.ops.aten.permute.default(arg8_1, [1, 0])
    select = torch.ops.aten.select.int(b__tensor_constant0, 0, 0)
    mul = torch.ops.aten.mul.Tensor(select, permute);  select = None
    select_1 = torch.ops.aten.select.int(b__tensor_constant0, 0, 1)
    index_select = torch.ops.aten.index_select.default(arg0_1, 0, arg11_1);  arg0_1 = None
    squeeze = torch.ops.aten.squeeze.dim(index_select, 0);  index_select = None
    mul_1 = torch.ops.aten.mul.Tensor(select_1, squeeze);  select_1 = squeeze = None
    add = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
    select_2 = torch.ops.aten.select.int(b__tensor_constant0, 0, 2);  b__tensor_constant0 = None
    add_1 = torch.ops.aten.add.Tensor(add, select_2);  add = select_2 = None
    relu = torch.ops.aten.relu.default(add_1);  add_1 = None
    sum_1 = torch.ops.aten.sum.dim_IntList(relu, [1]);  relu = None
    select_3 = torch.ops.aten.select.int(b__tensor_constant1, 0, 0)
    index_select_1 = torch.ops.aten.index_select.default(arg1_1, 0, arg11_1)
    squeeze_1 = torch.ops.aten.squeeze.dim(index_select_1, 0);  index_select_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(select_3, squeeze_1);  select_3 = squeeze_1 = None
    select_4 = torch.ops.aten.select.int(b__tensor_constant1, 0, 1)
    mul_3 = torch.ops.aten.mul.Tensor(select_4, arg9_1);  select_4 = None
    add_2 = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
    select_5 = torch.ops.aten.select.int(b__tensor_constant1, 0, 2);  b__tensor_constant1 = None
    add_3 = torch.ops.aten.add.Tensor(add_2, select_5);  add_2 = select_5 = None
    relu_1 = torch.ops.aten.relu.default(add_3);  add_3 = None
    select_6 = torch.ops.aten.select.int(b__tensor_constant2, 0, 0)
    unsqueeze = torch.ops.aten.unsqueeze.default(permute, 2)
    mul_4 = torch.ops.aten.mul.Tensor(select_6, unsqueeze);  select_6 = unsqueeze = None
    select_7 = torch.ops.aten.select.int(b__tensor_constant2, 0, 1)
    index_select_2 = torch.ops.aten.index_select.default(arg4_1, 1, arg11_1);  arg4_1 = None
    squeeze_2 = torch.ops.aten.squeeze.dim(index_select_2, 1);  index_select_2 = None
    mul_5 = torch.ops.aten.mul.Tensor(select_7, squeeze_2);  select_7 = squeeze_2 = None
    add_4 = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
    select_8 = torch.ops.aten.select.int(b__tensor_constant2, 0, 2);  b__tensor_constant2 = None
    add_5 = torch.ops.aten.add.Tensor(add_4, select_8);  add_4 = select_8 = None
    relu_2 = torch.ops.aten.relu.default(add_5);  add_5 = None
    sum_2 = torch.ops.aten.sum.dim_IntList(relu_2, [1, 2]);  relu_2 = None
    select_9 = torch.ops.aten.select.int(b__tensor_constant3, 0, 0)
    index_select_3 = torch.ops.aten.index_select.default(arg3_1, 1, arg11_1);  arg3_1 = None
    squeeze_3 = torch.ops.aten.squeeze.dim(index_select_3, 1);  index_select_3 = None
    mul_6 = torch.ops.aten.mul.Tensor(select_9, squeeze_3);  select_9 = squeeze_3 = None
    select_10 = torch.ops.aten.select.int(b__tensor_constant3, 0, 1);  b__tensor_constant3 = None
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(permute, 2)
    rsub = torch.ops.aten.rsub.Scalar(unsqueeze_1, 1);  unsqueeze_1 = None
    mul_7 = torch.ops.aten.mul.Tensor(select_10, rsub);  select_10 = rsub = None
    add_6 = torch.ops.aten.add.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
    relu_3 = torch.ops.aten.relu.default(add_6);  add_6 = None
    sum_3 = torch.ops.aten.sum.dim_IntList(relu_3, [1]);  relu_3 = None
    select_11 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    sum_4 = torch.ops.aten.sum.dim_IntList(permute, [1]);  permute = None
    mul_8 = torch.ops.aten.mul.Tensor(select_11, sum_4);  select_11 = sum_4 = None
    select_12 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1);  b__tensor_constant4 = None
    add_7 = torch.ops.aten.add.Tensor(mul_8, select_12);  mul_8 = select_12 = None
    relu_4 = torch.ops.aten.relu.default(add_7);  add_7 = None
    sum_5 = torch.ops.aten.sum.dim_IntList(sum_3, [1]);  sum_3 = None
    select_13 = torch.ops.aten.select.int(b__tensor_constant5, 0, 0)
    mul_9 = torch.ops.aten.mul.Tensor(select_13, arg5_1);  select_13 = arg5_1 = None
    select_14 = torch.ops.aten.select.int(b__tensor_constant5, 0, 1);  b__tensor_constant5 = None
    rsub_1 = torch.ops.aten.rsub.Scalar(relu_4, 1);  relu_4 = None
    mul_10 = torch.ops.aten.mul.Tensor(select_14, rsub_1);  select_14 = rsub_1 = None
    add_8 = torch.ops.aten.add.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
    relu_5 = torch.ops.aten.relu.default(add_8);  add_8 = None
    add_9 = torch.ops.aten.add.Tensor(sum_5, relu_5);  sum_5 = relu_5 = add_9 = None
    select_15 = torch.ops.aten.select.int(b__tensor_constant6, 0, 0)
    select_16 = torch.ops.aten.select.int(b__tensor_constant6, 0, 1)
    mul_11 = torch.ops.aten.mul.Tensor(select_16, sum_1);  select_16 = sum_1 = None
    add_10 = torch.ops.aten.add.Tensor(select_15, mul_11);  select_15 = mul_11 = None
    select_17 = torch.ops.aten.select.int(b__tensor_constant6, 0, 2)
    sum_6 = torch.ops.aten.sum.dim_IntList(relu_1, [1]);  relu_1 = None
    mul_12 = torch.ops.aten.mul.Tensor(select_17, sum_6);  select_17 = sum_6 = None
    add_11 = torch.ops.aten.add.Tensor(add_10, mul_12);  add_10 = mul_12 = None
    select_18 = torch.ops.aten.select.int(b__tensor_constant6, 0, 3)
    mul_13 = torch.ops.aten.mul.Tensor(select_18, sum_2);  select_18 = sum_2 = None
    add_12 = torch.ops.aten.add.Tensor(add_11, mul_13);  add_11 = mul_13 = None
    select_19 = torch.ops.aten.select.int(b__tensor_constant6, 0, 4);  b__tensor_constant6 = None
    index_select_4 = torch.ops.aten.index_select.default(arg2_1, 0, arg11_1);  arg2_1 = None
    squeeze_4 = torch.ops.aten.squeeze.dim(index_select_4, 0);  index_select_4 = None
    rsub_2 = torch.ops.aten.rsub.Scalar(squeeze_4, 1);  squeeze_4 = None
    mul_14 = torch.ops.aten.mul.Tensor(select_19, rsub_2);  select_19 = rsub_2 = None
    add_13 = torch.ops.aten.add.Tensor(add_12, mul_14);  add_12 = mul_14 = None
    relu_6 = torch.ops.aten.relu.default(add_13);  add_13 = None
    mv = torch.ops.aten.mv.default(arg6_1, relu_6);  arg6_1 = None
    select_20 = torch.ops.aten.select.int(b__tensor_constant7, 0, 0)
    sum_7 = torch.ops.aten.sum.default(arg8_1)
    sub = torch.ops.aten.sub.Tensor(sum_7, 8);  sum_7 = None
    mul_15 = torch.ops.aten.mul.Tensor(select_20, sub);  select_20 = sub = None
    select_21 = torch.ops.aten.select.int(b__tensor_constant7, 0, 1);  b__tensor_constant7 = None
    add_14 = torch.ops.aten.add.Tensor(mul_15, select_21);  mul_15 = select_21 = None
    relu_7 = torch.ops.aten.relu.default(add_14);  add_14 = None
    select_22 = torch.ops.aten.select.int(b__tensor_constant8, 0, 0)
    mul_16 = torch.ops.aten.mul.Tensor(select_22, relu_6);  select_22 = relu_6 = None
    select_23 = torch.ops.aten.select.int(b__tensor_constant8, 0, 1)
    mul_17 = torch.ops.aten.mul.Tensor(select_23, mv);  select_23 = mv = None
    add_15 = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
    select_24 = torch.ops.aten.select.int(b__tensor_constant8, 0, 2);  b__tensor_constant8 = None
    add_16 = torch.ops.aten.add.Tensor(arg10_1, relu_7)
    mul_18 = torch.ops.aten.mul.Tensor(select_24, add_16);  select_24 = add_16 = None
    add_17 = torch.ops.aten.add.Tensor(add_15, mul_18);  add_15 = mul_18 = None
    relu_8 = torch.ops.aten.relu.default(add_17);  add_17 = None
    index_select_5 = torch.ops.aten.index_select.default(arg7_1, 0, arg11_1);  arg7_1 = None
    squeeze_5 = torch.ops.aten.squeeze.dim(index_select_5, 0);  index_select_5 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(squeeze_5, 1);  squeeze_5 = None
    select_25 = torch.ops.aten.select.int(b__tensor_constant9, 0, 0)
    mul_19 = torch.ops.aten.mul.Tensor(select_25, relu_8);  select_25 = None
    select_26 = torch.ops.aten.select.int(b__tensor_constant9, 0, 1)
    mul_20 = torch.ops.aten.mul.Tensor(select_26, unsqueeze_2);  select_26 = unsqueeze_2 = None
    add_18 = torch.ops.aten.add.Tensor(mul_19, mul_20);  mul_19 = mul_20 = None
    select_27 = torch.ops.aten.select.int(b__tensor_constant9, 0, 2);  b__tensor_constant9 = None
    add_19 = torch.ops.aten.add.Tensor(add_18, select_27);  add_18 = select_27 = None
    relu_9 = torch.ops.aten.relu.default(add_19);  add_19 = None
    select_28 = torch.ops.aten.select.int(b__tensor_constant10, 0, 0)
    index_select_6 = torch.ops.aten.index_select.default(arg1_1, 0, arg11_1);  arg1_1 = arg11_1 = None
    squeeze_6 = torch.ops.aten.squeeze.dim(index_select_6, 0);  index_select_6 = None
    mul_21 = torch.ops.aten.mul.Tensor(select_28, squeeze_6);  select_28 = squeeze_6 = None
    select_29 = torch.ops.aten.select.int(b__tensor_constant10, 0, 1)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(relu_8, 1)
    mul_22 = torch.ops.aten.mul.Tensor(select_29, unsqueeze_3);  select_29 = unsqueeze_3 = None
    add_20 = torch.ops.aten.add.Tensor(mul_21, mul_22);  mul_21 = mul_22 = None
    select_30 = torch.ops.aten.select.int(b__tensor_constant10, 0, 2);  b__tensor_constant10 = None
    add_21 = torch.ops.aten.add.Tensor(add_20, select_30);  add_20 = select_30 = None
    relu_10 = torch.ops.aten.relu.default(add_21);  add_21 = None
    select_31 = torch.ops.aten.select.int(b__tensor_constant11, 0, 0)
    mul_23 = torch.ops.aten.mul.Tensor(select_31, arg8_1);  select_31 = arg8_1 = None
    add_22 = torch.ops.aten.add.Tensor(mul_23, relu_9);  mul_23 = relu_9 = None
    select_32 = torch.ops.aten.select.int(b__tensor_constant11, 0, 1)
    mul_24 = torch.ops.aten.mul.Tensor(select_32, arg9_1);  select_32 = arg9_1 = None
    select_33 = torch.ops.aten.select.int(b__tensor_constant11, 0, 2);  b__tensor_constant11 = None
    mul_25 = torch.ops.aten.mul.Tensor(select_33, relu_10);  select_33 = relu_10 = None
    add_23 = torch.ops.aten.add.Tensor(mul_24, mul_25);  mul_24 = mul_25 = None
    select_34 = torch.ops.aten.select.int(b__tensor_constant12, 0, 0)
    mul_26 = torch.ops.aten.mul.Tensor(select_34, arg10_1);  select_34 = arg10_1 = None
    select_35 = torch.ops.aten.select.int(b__tensor_constant12, 0, 1)
    add_24 = torch.ops.aten.add.Tensor(mul_26, select_35);  mul_26 = select_35 = None
    select_36 = torch.ops.aten.select.int(b__tensor_constant12, 0, 2);  b__tensor_constant12 = None
    sum_8 = torch.ops.aten.sum.default(relu_8);  relu_8 = None
    mul_27 = torch.ops.aten.mul.Tensor(select_36, sum_8);  select_36 = sum_8 = None
    add_25 = torch.ops.aten.add.Tensor(add_24, mul_27);  add_24 = mul_27 = None
    select_37 = torch.ops.aten.select.int(b__tensor_constant13, 0, 0);  b__tensor_constant13 = None
    mul_28 = torch.ops.aten.mul.Tensor(select_37, relu_7);  select_37 = relu_7 = None
    add_26 = torch.ops.aten.add.Tensor(add_25, mul_28);  add_25 = mul_28 = None
    relu_11 = torch.ops.aten.relu.default(add_26);  add_26 = None
    return (add_22, add_23, relu_11)
    