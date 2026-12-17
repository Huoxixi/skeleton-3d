# Security / 安全反馈

Please use [GitHub's private reporting form](https://github.com/Huoxixi/skeleton-3d/security/advisories/new)
for security issues affecting the latest release. Include the version, OS,
sanitized steps, impact and a minimal synthetic example. Do not share secrets,
videos or personal motion tracks. Please keep exploit details out of public issues.

安全问题请用上方私密入口提交，附版本、系统、最小复现步骤和影响范围。普通安装问题可走 Issue。

- 仅处理可信的模型、视频和角色文件。请保持视频解码器和 Blender 更新，并保留示例中的 `--disable-autoexec`。
- 动作文件可能包含可识别个人的运动特征。工程可能引用原角色、贴图和路径。公开前分别核实许可、知情同意与隐私。
- 模型下载脚本只在显式运行时联网并校验指定文件。视频提取、演示和 Blender 导出在本机执行。
