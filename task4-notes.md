# MicroDuck Task04 摆动旋转

- 在 Mac 上用 ONNX 跑公开 swing 策略（microduck-swing-policy.onnx，793928 字节）
- 命令：uv run --no-project --python 3.12 --with onnxruntime --with numpy
- 结果：input obs [1, 61]，output (1, 14)
- 零输入动作出现多个 ±1 饱和，策略靠本体感觉闭环纠偏，不是固定节拍动画
- 奖励不只是角度越大越好，还惩罚横向甩动、绳子松弛，把摆动锁在目标平面
- 累计转数 ≠ 严格峰峰摆幅（约 163-173°）
- MuJoCo 闭环回放未跑（Mac 无 CUDA），后续补
- 引用来源：Datawhale every-embodied MicroDuck 专题；Hugging Face HannesVonEssen/microduck-swing
