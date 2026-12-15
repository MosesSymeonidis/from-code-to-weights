# Generated PyTorch FX forward graph; see transition.pt2 for executable constants.



def forward(self, b__tensor_constant0, b__tensor_constant1, b__tensor_constant2, b__tensor_constant3, b__tensor_constant4, b__tensor_constant5, b__tensor_constant6, b__tensor_constant7, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1):
    select = torch.ops.aten.select.int(b__tensor_constant0, 0, 0)
    permute = torch.ops.aten.permute.default(arg3_1, [1, 0])
    mul = torch.ops.aten.mul.Tensor(select, permute);  select = permute = None
    select_1 = torch.ops.aten.select.int(b__tensor_constant0, 0, 1)
    index_select = torch.ops.aten.index_select.default(arg0_1, 0, arg6_1);  arg0_1 = None
    squeeze = torch.ops.aten.squeeze.dim(index_select, 0);  index_select = None
    mul_1 = torch.ops.aten.mul.Tensor(select_1, squeeze);  select_1 = squeeze = None
    add = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
    select_2 = torch.ops.aten.select.int(b__tensor_constant0, 0, 2);  b__tensor_constant0 = None
    add_1 = torch.ops.aten.add.Tensor(add, select_2);  add = select_2 = None
    relu = torch.ops.aten.relu.default(add_1);  add_1 = None
    sum_1 = torch.ops.aten.sum.dim_IntList(relu, [1]);  relu = None
    select_3 = torch.ops.aten.select.int(b__tensor_constant1, 0, 0)
    select_4 = torch.ops.aten.select.int(b__tensor_constant1, 0, 1);  b__tensor_constant1 = None
    mul_2 = torch.ops.aten.mul.Tensor(select_4, sum_1);  select_4 = sum_1 = None
    add_2 = torch.ops.aten.add.Tensor(select_3, mul_2);  select_3 = mul_2 = None
    relu_1 = torch.ops.aten.relu.default(add_2);  add_2 = None
    mv = torch.ops.aten.mv.default(arg1_1, relu_1);  arg1_1 = None
    select_5 = torch.ops.aten.select.int(b__tensor_constant2, 0, 0)
    sum_2 = torch.ops.aten.sum.default(arg3_1)
    sub = torch.ops.aten.sub.Tensor(sum_2, 8);  sum_2 = None
    mul_3 = torch.ops.aten.mul.Tensor(select_5, sub);  select_5 = sub = None
    select_6 = torch.ops.aten.select.int(b__tensor_constant2, 0, 1);  b__tensor_constant2 = None
    add_3 = torch.ops.aten.add.Tensor(mul_3, select_6);  mul_3 = select_6 = None
    relu_2 = torch.ops.aten.relu.default(add_3);  add_3 = None
    select_7 = torch.ops.aten.select.int(b__tensor_constant3, 0, 0)
    mul_4 = torch.ops.aten.mul.Tensor(select_7, relu_1);  select_7 = relu_1 = None
    select_8 = torch.ops.aten.select.int(b__tensor_constant3, 0, 1)
    mul_5 = torch.ops.aten.mul.Tensor(select_8, mv);  select_8 = mv = None
    add_4 = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
    select_9 = torch.ops.aten.select.int(b__tensor_constant3, 0, 2);  b__tensor_constant3 = None
    add_5 = torch.ops.aten.add.Tensor(arg5_1, relu_2)
    mul_6 = torch.ops.aten.mul.Tensor(select_9, add_5);  select_9 = add_5 = None
    add_6 = torch.ops.aten.add.Tensor(add_4, mul_6);  add_4 = mul_6 = None
    relu_3 = torch.ops.aten.relu.default(add_6);  add_6 = None
    select_10 = torch.ops.aten.select.int(b__tensor_constant4, 0, 0)
    mul_7 = torch.ops.aten.mul.Tensor(select_10, relu_3);  select_10 = None
    select_11 = torch.ops.aten.select.int(b__tensor_constant4, 0, 1)
    index_select_1 = torch.ops.aten.index_select.default(arg2_1, 0, arg6_1);  arg2_1 = arg6_1 = None
    squeeze_1 = torch.ops.aten.squeeze.dim(index_select_1, 0);  index_select_1 = None
    unsqueeze = torch.ops.aten.unsqueeze.default(squeeze_1, 1);  squeeze_1 = None
    mul_8 = torch.ops.aten.mul.Tensor(select_11, unsqueeze);  select_11 = unsqueeze = None
    add_7 = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
    select_12 = torch.ops.aten.select.int(b__tensor_constant4, 0, 2);  b__tensor_constant4 = None
    add_8 = torch.ops.aten.add.Tensor(add_7, select_12);  add_7 = select_12 = None
    relu_4 = torch.ops.aten.relu.default(add_8);  add_8 = None
    select_13 = torch.ops.aten.select.int(b__tensor_constant5, 0, 0)
    mul_9 = torch.ops.aten.mul.Tensor(select_13, arg5_1);  select_13 = arg5_1 = None
    select_14 = torch.ops.aten.select.int(b__tensor_constant5, 0, 1)
    add_9 = torch.ops.aten.add.Tensor(mul_9, select_14);  mul_9 = select_14 = None
    select_15 = torch.ops.aten.select.int(b__tensor_constant5, 0, 2);  b__tensor_constant5 = None
    sum_3 = torch.ops.aten.sum.default(relu_3);  relu_3 = None
    mul_10 = torch.ops.aten.mul.Tensor(select_15, sum_3);  select_15 = sum_3 = None
    add_10 = torch.ops.aten.add.Tensor(add_9, mul_10);  add_9 = mul_10 = None
    select_16 = torch.ops.aten.select.int(b__tensor_constant6, 0, 0);  b__tensor_constant6 = None
    mul_11 = torch.ops.aten.mul.Tensor(select_16, relu_2);  select_16 = relu_2 = None
    add_11 = torch.ops.aten.add.Tensor(add_10, mul_11);  add_10 = mul_11 = None
    relu_5 = torch.ops.aten.relu.default(add_11);  add_11 = None
    select_17 = torch.ops.aten.select.int(b__tensor_constant7, 0, 0);  b__tensor_constant7 = None
    mul_12 = torch.ops.aten.mul.Tensor(select_17, arg3_1);  select_17 = arg3_1 = None
    add_12 = torch.ops.aten.add.Tensor(mul_12, relu_4);  mul_12 = relu_4 = None
    return (add_12, arg4_1, relu_5)
    