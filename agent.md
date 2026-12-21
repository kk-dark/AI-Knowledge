# 仓库协作规范

## Git Commit 规范

所有提交消息遵循 Conventional Commits 格式：

```text
<type>(<scope>): <subject>
```

常用 `type`：

- `feat` 新增功能
- `fix` 修复问题
- `docs` 文档变更
- `style` 代码格式或排版变更
- `refactor` 重构
- `perf` 性能优化
- `test` 测试相关变更
- `build` 构建系统或依赖变更
- `ci` 持续集成配置变更
- `chore` 其他维护性变更
- `revert` 回滚提交

提交标题使用祈使语气，简洁描述本次变更，不以句号结尾。提交应保持单一目的，避免将互不相关的修改放在同一个提交中。

示例：

```text
docs: add AI knowledge map
fix(parser): handle empty input
```

## 变更与同步流程

每次变更完成后必须按以下顺序执行：

1. 检查变更内容，确认没有敏感信息或无关文件。
2. 运行适用于本次变更的检查或测试。
3. 使用符合 Conventional Commits 的消息提交到本地 Git 仓库。
4. 将当前分支推送到 GitHub 远程仓库。
5. 确认本地分支与远程分支同步，且工作区没有未提交的变更。

默认远程仓库为 `origin`，默认分支为 `main`。推送前应先同步远程更新，禁止使用强制推送覆盖他人提交。
