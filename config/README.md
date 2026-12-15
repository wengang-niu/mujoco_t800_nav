# config/

本目录留给工程中**独立于 MuJoCo 模型**的配置文件（如训练超参、评测配置等）。

机器人配置 `t800.yaml` 与其控制的模型强绑定，放在 [../mujoco/t800.yaml](../mujoco/t800.yaml)
（加载方 `source/common/config.py` 的 `DEFAULT_CONFIG_PATH` 指向该处）。

路径类的全局常量集中在 `source/common/paths.py`，新增路径请在那里登记。
