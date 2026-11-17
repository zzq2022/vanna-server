## Agent skills

### Issue tracker

Issues live as local Markdown files under `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Domain docs

This is a single-context repo using root `GLOSSARY.md` and `docs/adr/`. See `docs/agents/domain.md`.

## Engineering Discipline

在修改本仓库代码、API 或技能定义时，无条件遵守以下工程红线：

1. **契约与标准件优先（Standard-First）**
   - 实现新逻辑前先检查现有资产。
   - 前端复用既有组件与设计规范；后端统一使用既有响应包装、错误处理和基类。
   - 扩展已有能力时复用现有入口，不就地另起炉灶。

2. **零魔法值（Zero Magic Values）**
   - 业务代码不散落硬编码的超时时长、重试次数、阈值、状态字符串或颜色间距。
   - 常量统一收敛到枚举、配置文件（`.env` / settings）或共享常量，确保改一处即可全库生效。

3. **先查后写（DRY）**
   - 编写转换、校验、清洗或工具函数前，先检索公共库和现有工具。
   - 通用逻辑下沉到公共模块，避免重复实现。

4. **即时清理（Clean-as-you-go）**
   - 重构或迭代后物理删除被替代的旧函数、废弃文件和未使用的 import。
   - 不用大段注释保存旧代码；版本历史由 Git 留痕。

### 交付自检

宣布改动完成前逐项确认：

- 是否复用了现有组件、函数和响应/错误契约？
- 是否存在散落的硬编码值？
- 旧逻辑与废弃引用是否已彻底删除？
