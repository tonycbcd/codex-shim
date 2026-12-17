# WorkBuddy2API-Hub 安装、部署与 codex-shim 接入

## 1. 目的与边界

本文说明如何在 Linux 主机上安装和运行第三方 `WorkBuddy2API-Hub`，通过本机回环端口向 `codex-shim` 提供 OpenAI-compatible 上游，并给出凭据、迁移、升级和排障步骤。

- `WorkBuddy2API-Hub` 是独立第三方开源网关，不是 `codex-shim` 的内部组件；它拥有独立的进程、账号、用量数据和面板。
- `codex-shim` 不整合、不启动、不管理该网关，只通过 `provider=generic-chat-completion-api` 把 `http://127.0.0.1:8788/v1` 当作外部上游。
- 当前 `codex-shim` 同时支持按模型 slug 选择 `workbuddy-*` 和完整 prompt 前缀 `[workbuddy-<slug>]`（例如 `[workbuddy-deepseek-flash]`）；前缀中的 slug 必须存在于 `models.json`，不支持单独的 `[workbuddy]`。
- 本文不包含任何真实密钥、面板口令、Token 或密码哈希。
- 当前网关已导入 1 个可用账号（`accounts=1`、`accounts_ready=1`），已实测 Free 账号可用模型；新部署未导入账号时仍会出现 `accounts=0`、`accounts_ready=0`，此时需导入可用账号并确认 `accounts_ready > 0` 后再按第 9 节验证。当前账号为 Free，仅能使用非 PRO 模型。

## 2. 部署快照

| 项目 | 当前值 |
| --- | --- |
| 文档日期 | 2026-12-17 |
| 上游仓库 | `https://github.com/niyouqianma/workbuddy2api-hub.git` |
| 当前版本 / commit | `v2.7.8` / `9fd936f`（完整：`9fd936fcd3ea05efe020f30146da0afefb0d368e`） |
| 安装路径 | `/opt/workbuddy2api-hub` |
| 监听地址 | `127.0.0.1:8788` |
| Python 要求 / 本机版本 | 上游 Python 3.9+；本机 `/usr/bin/python3` 为 `3.12.3` |
| 启动入口 | `/usr/bin/python3 -X utf8 /opt/workbuddy2api-hub/backend/wb_proxy.py` |
| 当前健康状态 | `/health`：`ok=true`、`accounts=1`、`accounts_ready=1`、`api_key_required=true` |
| 当前模型目录 | 带正确 API Key 的 `/v1/models` 授权后实测约 31–32 个模型（授权前快照 18 个；数量随上游和账号目录刷新变化，不作为固定验收值）；无可用账号时推理返回 503（账号缺失，不是路由失败） |
| s6 持久配置 | `/etc/s6-overlay/s6-rc.d/svc-workbuddy2api/`，并注册到 `/etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api` |
| 当前运行实例 | `/run/service/svc-workbuddy2api`（运行时 fallback 实例） |
| codex-shim 进程 | `/opt/codes/codex-shim/.venv/bin/python -m codex_shim.server --host 0.0.0.0 --port 8765` |
| codex-shim 状态 | `/health`：`models=14`；`/v1/models` 包含 4 个 `workbuddy-*` slug |
| codex-shim 配置源 | 服务进程 `HOME=/config`，实际为 `/config/.codex-shim/models.json`（当前 `0600 abc:abc`，目标机按实际服务用户调整） |

> `/root/.codex-shim/models.json` 不是当前 codex-shim 服务使用的文件；当前服务使用的是 `/config/.codex-shim/models.json`。

## 3. 架构与数据流

```text
Codex / Codex CLI
  └─ 选择 workbuddy-* 模型 → codex-shim 127.0.0.1:8765
       └─ provider=generic-chat-completion-api
            └─ HTTP → WorkBuddy2API-Hub 127.0.0.1:8788/v1
                 └─ 已导入的 WorkBuddy 账号 → 第三方上游
```

- 接入 WorkBuddy 时，`codex-shim` 只保存四个模型映射和上游 API Key，运行代码不包含 WorkBuddy 账号逻辑。
- 网关独立管理账号、用量和面板；当前部署通过 `/etc/workbuddy2api/api.key` 提供推理 API Key，并由 `codex-shim` 模型配置使用同一个值。
- 网关升级、重启或故障不影响 `codex-shim` 代码，但会导致 `workbuddy-*` 请求失败。
- 两端仅通过本机 HTTP 连接，不应跨主机暴露 8788 端口。

## 4. 前置条件与安全边界

- 需要 root 或受权运维账号；需要 Python 3.9+（本机 `/usr/bin/python3` 为 3.12.3）、`git`、`curl`、`openssl`。
- **仅限本机回环访问**：网关必须绑定 `--host 127.0.0.1`，不要把 8788 暴露到公网，也不要通过公网反向代理直接转发；禁止改成 `0.0.0.0` 作为默认公网部署。
- 第三方网关没有 SLA，可能受上游风控、封号、限流、额度或接口变化影响；建议使用测试账号，不要使用主账号或共享账号。
- 凭据目录和状态目录保持 `0700`，凭据文件目标权限为 `0600`；当前 `/var/lib/workbuddy2api/accounts/*.json` 中除 `settings.json` 外的账号凭据文件实际为 `0644 root:root`（父目录 `0700 root:root`），包含账号 token/apiKey，迁移或加固时建议收紧为 `0600 root:root`，不要把现状误记为已修复。不要把 API Key、面板密码、密码哈希或备份文件提交到 Git、发到群聊或写进日志。
- 首次打开面板并登录后，立即修改面板密码；即使使用上游默认初始口令，也只能用于首次登录，不得长期保留。
- 当前部署的网关进程以本机回环方式运行，已实测 Free 账号下 `workbuddy-deepseek-flash`（`deepseek-v4.1-flash`）和 `workbuddy-glm-flash`（`glm-5.3-flash`）端到端返回 HTTP 200；`workbuddy-cheap`（`gpt-6-luna`）和 `workbuddy-sol`（`gpt-6.1-sol`）对应的上游模型仅限 PRO，当前 Free 账号下返回 HTTP 503。新部署在 `accounts_ready > 0` 前仍不应宣称端到端推理可用。

## 5. 目录与权限

| 路径 | 权限 / 所有者（当前） | 用途与说明 |
| --- | --- | --- |
| `/opt/workbuddy2api-hub/` | `0700 root:root` | 上游源码目录，固定到已审核版本 / commit；当前仅 root 可读 |
| `/etc/workbuddy2api/` | `0700 root:root` | 网关凭据目录 |
| `/etc/workbuddy2api/api.key` | `0600 root:root` | 运行用 API Key；s6 的 `run` 脚本读取并导出 `API_KEY` |
| `/etc/workbuddy2api/panel.pass` | `0600 root:root` | 运维留存的明文密码提示；不是运行认证源，实际面板哈希/盐在 `accounts/settings.json` |
| `/var/lib/workbuddy2api/` | `0700 root:root` | 网关状态根目录 |
| `/var/lib/workbuddy2api/accounts/` | `0700 root:root` | 账号、账号配置及面板认证数据 |
| `/var/lib/workbuddy2api/accounts/*.json`（账号凭据文件，`settings.json` 除外） | 当前 `0644 root:root`；建议迁移/加固为 `0600 root:root` | 包含账号 token/apiKey，属于凭据文件；不要将当前 `0644` 权限误记为已修复 |
| `/var/lib/workbuddy2api/accounts/settings.json` | `0600 root:root` | 面板密码 PBKDF2 哈希/盐及网关设置；迁移时必须保留且不得放宽权限 |
| `/var/lib/workbuddy2api/usage/` | `0700 root:root` | 用量、账本及运行记录 |
| `/etc/s6-overlay/s6-rc.d/svc-workbuddy2api/` | `0755 root:root` | s6-overlay 持久服务定义目录 |
| `/etc/s6-overlay/s6-rc.d/svc-workbuddy2api/type` | `0644 root:root` | 内容为 `longrun` |
| `/etc/s6-overlay/s6-rc.d/svc-workbuddy2api/run` | `0755 root:root` | 读取 API Key、导出环境变量并启动 `wb_proxy.py` |
| `/etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api` | `0644 root:root` | 空文件；将服务注册到 s6-overlay 的 `user` bundle |
| `/run/service/svc-workbuddy2api/` | `0755 root:root` | 当前运行时 fallback supervise 实例；不是跨容器重启的持久来源 |
| `/config/.codex-shim/models.json` | `0600 abc:abc` | 当前 codex-shim 实际配置源（因服务 `HOME=/config`）；目标机按实际服务用户调整 |
| `/root/.codex-shim/models.json` | `0600 root:root` | 当前 codex-shim 未使用；不要误改此文件作为当前服务配置 |
| `/opt/codes/codex-shim/.codex-shim/custom_model_catalog.json` | `0644 root:root` | 生成的模型目录；可重建，不是配置源 |

## 6. 全新安装

以下命令以 root 或具备 `sudo` 权限的部署用户执行。固定版本，不要直接跟踪 `main`。

### 6.1 拉取固定版本

```bash
sudo git clone https://github.com/niyouqianma/workbuddy2api-hub.git /opt/workbuddy2api-hub
sudo git -C /opt/workbuddy2api-hub fetch --tags --force origin
sudo git -C /opt/workbuddy2api-hub checkout --detach 9fd936fcd3ea05efe020f30146da0afefb0d368e
sudo chown -R root:root /opt/workbuddy2api-hub
sudo chmod 0700 /opt/workbuddy2api-hub
sudo git -C /opt/workbuddy2api-hub describe --tags --always
```

### 6.2 创建目录和 API Key

```bash
sudo install -d -m 0700 -o root -g root /etc/workbuddy2api
sudo install -d -m 0700 -o root -g root /var/lib/workbuddy2api
sudo install -d -m 0700 -o root -g root /var/lib/workbuddy2api/accounts
sudo install -d -m 0700 -o root -g root /var/lib/workbuddy2api/usage

# 仅示意生成方式；输出直接写入受保护文件，不打印到终端
sudo sh -c 'umask 077; openssl rand -hex 32 > /etc/workbuddy2api/api.key'
sudo chown root:root /etc/workbuddy2api/api.key
sudo chmod 0600 /etc/workbuddy2api/api.key
```

如果从已有主机安全迁移 API Key，用下面方式覆盖创建，不要在命令行、日志或文档中打印 Key：

```bash
sudo install -m 0600 -o root -g root /secure/path/to/api.key /etc/workbuddy2api/api.key
```

保持 `api.key` 为单行文本并以换行结尾，以兼容 s6 脚本中的 `IFS= read -r`。

账号凭据文件（`/var/lib/workbuddy2api/accounts/*.json`，`settings.json` 除外）包含账号 token/apiKey；当前部署中这些文件为 `0644 root:root`（父目录 `0700 root:root`），迁移或加固时建议改为 `0600 root:root`，不得把当前权限视为已修复。

### 6.3 首次启动面板并修改密码

前台调试启动（不要与已占用的 8788 实例同时运行）：

```bash
API_KEY="$(tr -d '\r\n' < /etc/workbuddy2api/api.key)"
export API_KEY
export PYTHONUNBUFFERED=1
export WB_MAX_CONCURRENT_CHAT=4
exec /usr/bin/python3 -X utf8 /opt/workbuddy2api-hub/backend/wb_proxy.py \
  --host 127.0.0.1 --port 8788 \
  --accounts-dir /var/lib/workbuddy2api/accounts \
  --usage-dir /var/lib/workbuddy2api/usage
```

启动后打开 `http://127.0.0.1:8788/` 登录管理面板，立即修改面板密码。上游默认初始口令只能完成首次登录，不得长期保留。

`/etc/workbuddy2api/panel.pass` 只是运维保存的明文提示，不参与运行时认证。若保留该文件，必须维持 `0600 root:root`，更推荐改用密码管理器；实际密码哈希/盐位于 `/var/lib/workbuddy2api/accounts/settings.json`（PBKDF2，`0600`）。

## 7. s6-overlay 部署

`s6-overlay` 持久定义用于容器重启后拉起服务。当前 `/run/service/svc-workbuddy2api` 是运行时 fallback 实例；两者不是同一个来源。

### 7.1 服务文件

`/etc/s6-overlay/s6-rc.d/svc-workbuddy2api/type` 内容：

```text
longrun
```

`/etc/s6-overlay/s6-rc.d/svc-workbuddy2api/run` 内容（与当前部署一致）：

```bash
#!/usr/bin/with-contenv bash
# shellcheck shell=bash
set -euo pipefail
IFS= read -r API_KEY < /etc/workbuddy2api/api.key
export API_KEY
export PYTHONUNBUFFERED=1
export WB_MAX_CONCURRENT_CHAT=4
exec /usr/bin/python3 -X utf8 /opt/workbuddy2api-hub/backend/wb_proxy.py --host 127.0.0.1 --port 8788 --accounts-dir /var/lib/workbuddy2api/accounts --usage-dir /var/lib/workbuddy2api/usage
```

### 7.2 创建文件、权限和注册

```bash
sudo install -d -m 0755 -o root -g root /etc/s6-overlay/s6-rc.d/svc-workbuddy2api
sudo sh -c 'printf "%s\n" longrun > /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/type'
sudo tee /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/run >/dev/null <<'S6_RUN'
#!/usr/bin/with-contenv bash
# shellcheck shell=bash
set -euo pipefail
IFS= read -r API_KEY < /etc/workbuddy2api/api.key
export API_KEY
export PYTHONUNBUFFERED=1
export WB_MAX_CONCURRENT_CHAT=4
exec /usr/bin/python3 -X utf8 /opt/workbuddy2api-hub/backend/wb_proxy.py --host 127.0.0.1 --port 8788 --accounts-dir /var/lib/workbuddy2api/accounts --usage-dir /var/lib/workbuddy2api/usage
S6_RUN

sudo chown root:root \
  /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/type \
  /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/run
sudo chmod 0644 /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/type
sudo chmod 0755 /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/run

sudo install -d -m 0755 -o root -g root /etc/s6-overlay/s6-rc.d/user/contents.d
sudo truncate -s 0 /etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api
sudo chown root:root /etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api
sudo chmod 0644 /etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api
```

- 注册文件必须存在且为空；写入上述内容后，持久定义在**容器重启**时由 s6-overlay 加载。
- 不要直接执行会扰动现有服务的 `s6-rc-update`。需要生效持久配置时，安排容器重启窗口并复验。
- 运行时 fallback 实例当前由 `/run/service/svc-workbuddy2api` 管理；可在确认不会影响其他服务时用 `s6-svc -d` / `s6-svc -u` 控制。

### 7.3 检查命令

```bash
pgrep -af '[w]b_proxy\.py'
ss -ltnp '( sport = :8788 )'
s6-svstat /run/service/svc-workbuddy2api
ls -l /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/type \
  /etc/s6-overlay/s6-rc.d/svc-workbuddy2api/run \
  /etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api
```

预期：进程指向 `/opt/workbuddy2api-hub/backend/wb_proxy.py`，监听地址为 `127.0.0.1:8788`，`s6-svstat` 显示 `up`，`type` 为 `longrun`，`run` 为可执行文件，注册文件为空。

## 8. codex-shim 接入

### 8.1 配置源与实际路径

- `codex-shim` 的配置源是服务进程 `HOME` 下的 `.codex-shim/models.json`。
- 当前服务进程 `HOME=/config`，所以实际配置源是 `/config/.codex-shim/models.json`（当前 `0600 abc:abc`）；目标机按实际服务用户调整。
- `/root/.codex-shim/models.json` 不是当前服务使用的文件。
- `/opt/codes/codex-shim/.codex-shim/custom_model_catalog.json` 可由 `codex-shim generate` 重建，但不是配置源；不要只改 catalog 而不改 `models.json`。

### 8.2 四个模型映射

下面是需要合并到现有 `customModels` 数组中的四条完整 JSON 条目示例。**不要覆盖整个 `models.json`，保留已有模型。** `api_key` 必须替换为 `/etc/workbuddy2api/api.key` 对应的值；也可在单条配置中移除 `api_key`，改用 `api_key_env` 指向环境变量名。禁止提交真实值。

```json
{
  "customModels": [
    {
      "slug": "workbuddy-cheap",
      "model": "gpt-6-luna",
      "display_name": "WorkBuddy Cheap (GPT-6 Luna)",
      "provider": "generic-chat-completion-api",
      "base_url": "http://127.0.0.1:8788/v1",
      "api_key": "REPLACE_WITH_WORKBUDDY_API_KEY",
      "no_image_support": true,
      "max_context_limit": 128000
    },
    {
      "slug": "workbuddy-glm-flash",
      "model": "glm-5.3-flash",
      "display_name": "WorkBuddy GLM-5.3 Flash",
      "provider": "generic-chat-completion-api",
      "base_url": "http://127.0.0.1:8788/v1",
      "api_key": "REPLACE_WITH_WORKBUDDY_API_KEY",
      "no_image_support": true,
      "max_context_limit": 128000
    },
    {
      "slug": "workbuddy-deepseek-flash",
      "model": "deepseek-v4.1-flash",
      "display_name": "WorkBuddy DeepSeek V4.1 Flash",
      "provider": "generic-chat-completion-api",
      "base_url": "http://127.0.0.1:8788/v1",
      "api_key": "REPLACE_WITH_WORKBUDDY_API_KEY",
      "no_image_support": true,
      "max_context_limit": 128000
    },
    {
      "slug": "workbuddy-sol",
      "model": "gpt-6.1-sol",
      "display_name": "WorkBuddy GPT-6.1 Sol",
      "provider": "generic-chat-completion-api",
      "base_url": "http://127.0.0.1:8788/v1",
      "api_key": "REPLACE_WITH_WORKBUDDY_API_KEY",
      "no_image_support": true,
      "max_context_limit": 128000
    }
  ]
}
```

当前账号可用性：`workbuddy-deepseek-flash`（`deepseek-v4.1-flash`）与 `workbuddy-glm-flash`（`glm-5.3-flash`）当前 Free 账号可用，已完成端到端验证（HTTP 200，返回 `OK`）；`workbuddy-cheap`（`gpt-6-luna`）与 `workbuddy-sol`（`gpt-6.1-sol`）对应的上游模型带 `entitlement.required=standard`，仅限 PRO 账号，在当前 Free 账号下返回 HTTP 503。

### 8.3 校验权限并生成 catalog

```bash
# 校验 JSON，不打印文件内容
sudo /usr/bin/python3 -m json.tool /config/.codex-shim/models.json >/dev/null

# 当前 codex-shim 进程以 root:root 运行；/config/.codex-shim/models.json 当前属主为 abc:abc。
# 迁移后确保实际运行 codex-shim 的用户可读，并保持 0600；如需调整属主，替换占位后执行：
# sudo chown <codex-shim-user>:<codex-shim-group> /config/.codex-shim/models.json
sudo chmod 0600 /config/.codex-shim/models.json

# HOME 必须与 codex-shim 服务一致，才能读取正确的认证和默认设置路径
sudo env HOME=/config /opt/codes/codex-shim/.venv/bin/codex-shim \
  --settings /config/.codex-shim/models.json generate
```

`generate` 会生成 `/opt/codes/codex-shim/.codex-shim/custom_model_catalog.json`（以及本地 `.codex-shim/config.toml`），不会修改 `models.json`；它仅用于客户端模型目录，不是配置源。

`codex-shim` 支持完整 `[workbuddy-<slug>]` prompt 前缀（例如 `[workbuddy-deepseek-flash]`），slug 必须存在于 `models.json`；不支持单独的 `[workbuddy]`。同一 session 的后续无前缀请求和 `/v1/responses/compact` 保持该 WorkBuddy 路由，新的显式前缀可覆盖此前平台。

## 9. 验证

### 9.1 WorkBuddy 健康检查

```bash
curl -fsS http://127.0.0.1:8788/health \
  | /usr/bin/python3 -c 'import json,sys; d=json.load(sys.stdin); print({k: d.get(k) for k in ("ok","accounts","accounts_ready","api_key_required")})'
```

当前快照预期：`ok=true`、`accounts=1`、`accounts_ready=1`、`api_key_required=true`（当前账号为 Free，仅能使用非 PRO 模型）。新部署未导入账号时仍可能显示 `accounts=0`、`accounts_ready=0`，此时推理端点返回 503 属于账号缺失，不是路由失败。

### 9.2 读取 Key 后检查 WorkBuddy 模型列表

```bash
WB_API_KEY="$(tr -d '\r\n' < /etc/workbuddy2api/api.key)"
curl -fsS http://127.0.0.1:8788/v1/models \
  -H "Authorization: Bearer ${WB_API_KEY}" \
  | /usr/bin/python3 -c 'import json,sys; ids=[m["id"] for m in json.load(sys.stdin)["data"]]; need={"gpt-6-luna","glm-5.3-flash","deepseek-v4.1-flash","gpt-6.1-sol"}; print("models=", len(ids), "mapped=", sorted(need & set(ids)))'
unset WB_API_KEY
```

预期：授权后实测约 31–32 个模型（授权前快照 18 个；数量随上游和账号目录刷新变化，不作为固定验收值），`mapped` 包含上述 4 个模型 ID；不得把 Key 打印到终端或日志。

### 9.3 检查 codex-shim

```bash
curl -fsS http://127.0.0.1:8765/health \
  | /usr/bin/python3 -c 'import json,sys; d=json.load(sys.stdin); print({k: d.get(k) for k in ("ok","models")})'
curl -fsS http://127.0.0.1:8765/v1/models \
  | /usr/bin/python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"] if m["id"].startswith("workbuddy-")])'
```

当前快照预期：`ok=true`、`models=14`；`/v1/models` 包含 `workbuddy-cheap`、`workbuddy-glm-flash`、`workbuddy-deepseek-flash`、`workbuddy-sol` 四个 slug。

### 9.4 导入账号后的可选推理验证

当前已授权且 `accounts_ready=1`，已实测 Free 映射端到端返回 HTTP 200；如目标环境尚未导入账号，仍需先确认返回值大于 0：

```bash
curl -fsS http://127.0.0.1:8788/health \
  | /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin).get("accounts_ready", 0))'
```

当前 Free 账号已通过以下推理验证命令：

```bash
# 直接调用 WorkBuddy（Free 可用模型）
WB_API_KEY="$(tr -d '\r\n' < /etc/workbuddy2api/api.key)"
curl -fsS http://127.0.0.1:8788/v1/chat/completions \
  -H "Authorization: Bearer ${WB_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16}'
unset WB_API_KEY

# 经 codex-shim 的完整链路（Free 可用映射）
curl -fsS http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"workbuddy-deepseek-flash","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16}'
```

`workbuddy-glm-flash`（`glm-5.3-flash`）同样是当前 Free 可用映射；`workbuddy-cheap`（`gpt-6-luna`）与 `workbuddy-sol`（`gpt-6.1-sol`）需要 PRO 账号，当前 Free 账号会返回 HTTP 503。

## 10. 迁移清单

### 10.1 路径处理

| 路径 | 迁移动作 | 权限 / 凭据要求 |
| --- | --- | --- |
| `/opt/workbuddy2api-hub/` | 推荐按固定 commit 重新 clone；也可整体复制 | `0700 root:root`；不要复制 `.git` 指向未审核分支 |
| `/var/lib/workbuddy2api/accounts/` | **必须复制**，保留账号、设置和 `settings.json` | 目录保持 `0700 root:root`；`settings.json` 为 `0600`，含面板 PBKDF2 哈希/盐，禁止放宽 |
| `/var/lib/workbuddy2api/accounts/*.json`（账号凭据文件，`settings.json` 除外） | **必须复制**，不能遗漏账号凭据 | 当前实际为 `0644 root:root`（父目录 `0700 root:root`），包含账号 token/apiKey；迁移/加固时建议收紧为 `0600 root:root`，不得把现状误写为已修复 |
| `/var/lib/workbuddy2api/usage/` | **必须复制**，保留用量和账本 | `0700 root:root` |
| `/etc/workbuddy2api/api.key` | **安全迁移或重新生成**；重新生成后同步更新 codex-shim 的四个 `api_key` | `0600 root:root`；不得打印或提交真实值 |
| `/etc/workbuddy2api/panel.pass` | 运维明文提示，非运行必需；优先不复制并改存密码管理器 | 若保留则 `0600 root:root`；不得入 Git、日志或文档 |
| `/etc/s6-overlay/s6-rc.d/svc-workbuddy2api/` | 按第 7 节重建 | 目录 `0755`，`type` `0644`，`run` `0755`，均 `root:root` |
| `/etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api` | 重建空注册文件 | `0644 root:root`，内容为空 |
| codex-shim 实际运行环境下的 `$HOME/.codex-shim/models.json` | 合并四个 `workbuddy-*` 条目；当前为 `/config/.codex-shim/models.json` | `0600`，确保 codex-shim 服务用户可读（当前进程 `root:root`，文件属主 `abc:abc`） |
| `/opt/codes/codex-shim/.codex-shim/custom_model_catalog.json` | 可重建，不需作为配置迁移 | 由 `codex-shim generate` 生成，不是配置源 |
| `/root/.codex-shim/models.json` | 当前服务不使用；不要误当作 `/config` 下的配置 | 仅在目标服务 `HOME=/root` 时才作为实际配置源 |

### 10.2 安全打包与恢复示例

**备份前必须先停止源网关（或使用一致性快照），再备份 `accounts`/`usage`，避免 SQLite/JSONL 写入期间得到不一致快照。** 当前部署可先执行：

```bash
s6-svc -d /run/service/svc-workbuddy2api
```

备份包包含凭据和账号数据，必须放在受保护目录并以 `0600` 保存，不得上传公共存储：

```bash
sudo sh -c 'umask 077; tar -C / -cpzf "/root/workbuddy2api-migration-$(date +%Y%m%d-%H%M%S).tar.gz" var/lib/workbuddy2api etc/workbuddy2api etc/s6-overlay/s6-rc.d/svc-workbuddy2api etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api'
```

在目标机恢复前仍先停目标网关；确认归档来源可信后再解包，并复核权限：

```bash
sudo tar -C / -xpzf /secure/path/workbuddy2api-migration-YYYYMMDD-HHMMSS.tar.gz
sudo chmod 0700 /var/lib/workbuddy2api /var/lib/workbuddy2api/accounts /var/lib/workbuddy2api/usage /etc/workbuddy2api
sudo find /var/lib/workbuddy2api/accounts -maxdepth 1 -type f -name '*.json' -exec chmod 0600 {} +
sudo chmod 0600 /etc/workbuddy2api/api.key
sudo find /var/lib/workbuddy2api /etc/workbuddy2api -maxdepth 2 -printf '%M %u:%g %p\n'
```

若使用 `scp`/`rsync` 而不是 tar，迁移后必须显式恢复目录 `0700`、凭据文件 `0600` 和属主 `root:root`，不能放宽。

### 10.3 迁移后验证

1. 核对 `stat`/`find` 输出：状态和凭据目录为 `0700 root:root`，`settings.json`、`api.key` 及账号凭据 JSON 为 `0600 root:root`；当前源环境账号凭据 JSON 实际仍为 `0644 root:root`，迁移/加固时须收紧，不能视为已修复。
2. 检查 `s6-svstat /run/service/svc-workbuddy2api` 为 `up`，`ss -ltnp '( sport = :8788 )'` 仅监听 `127.0.0.1:8788`。
3. 执行第 9.1、9.2 节：`/health` 与源环境账号状态一致（当前授权快照为 `accounts=1`、`accounts_ready=1`）；`/v1/models` 授权后实测约 31–32 个模型（授权前快照 18 个；数量随上游和账号目录刷新变化，不作为固定验收值），且包含 `gpt-6-luna`、`glm-5.3-flash`、`deepseek-v4.1-flash`、`gpt-6.1-sol` 四个映射 ID；同时通过 `entitlement.required=standard` 核对 PRO 模型，并验证 Free/PRO 可用性差异。
4. 执行第 9.3 节：codex-shim `/v1/models` 包含四个 `workbuddy-*` slug；核对实际路径 `/config/.codex-shim/models.json` 的权限为 `0600`。
5. 执行第 9.4 节推理测试：当前 Free 账号应验证 `workbuddy-deepseek-flash` 与 `workbuddy-glm-flash` 返回 HTTP 200；`workbuddy-cheap` 与 `workbuddy-sol` 当前应返回 HTTP 503（仅限 PRO）。若 `accounts_ready=0`，先导入可用账号再测。

## 11. 升级与维护

1. 停当前运行时实例，并确认进程已退出：

```bash
s6-svc -d /run/service/svc-workbuddy2api
s6-svstat /run/service/svc-workbuddy2api
```

2. 以 `umask 077` 备份状态、凭据和 s6 定义（归档含敏感数据，必须受限保存）：

```bash
sudo sh -c 'umask 077; tar -C / -cpzf "/root/workbuddy2api-backup-$(date +%Y%m%d-%H%M%S).tar.gz" var/lib/workbuddy2api etc/workbuddy2api etc/s6-overlay/s6-rc.d/svc-workbuddy2api etc/s6-overlay/s6-rc.d/user/contents.d/svc-workbuddy2api'
```

3. 拉取并固定到已审核的版本/commit，不要直接使用浮动的 `main`：

```bash
TARGET_COMMIT=REPLACE_WITH_REVIEWED_COMMIT_SHA
sudo git -C /opt/workbuddy2api-hub fetch --tags --prune origin
sudo git -C /opt/workbuddy2api-hub checkout --detach "${TARGET_COMMIT}"
sudo git -C /opt/workbuddy2api-hub describe --tags --always
```

4. 启动并复验：

```bash
s6-svc -u /run/service/svc-workbuddy2api
s6-svstat /run/service/svc-workbuddy2api
curl -fsS http://127.0.0.1:8788/health \
  | /usr/bin/python3 -m json.tool
```

随后执行第 9.2、9.3 节；只有 `accounts_ready > 0` 时才执行第 9.4 节。若升级涉及 s6 文件变更，仍需安排容器重启让持久定义生效，不要直接执行 `s6-rc-update`。回滚时停止服务，checkout 回上一固定 commit，按同样步骤复验；涉及数据结构变化时先恢复到升级前备份。

## 12. 排障

| 现象 | 检查与处理 |
| --- | --- |
| WorkBuddy 返回 `401` | 确认请求携带了 Bearer Key，且 `/etc/workbuddy2api/api.key` 与 codex-shim 中对应 `api_key` 一致；若在面板或运维流程中轮换过 Key，需同步更新配置。不要输出或记录密钥内容。 |
| `/health` 显示 `accounts=0` / `accounts_ready=0`，推理返回 `503` | 这是没有可用账号，不是模型路由失败。到 `http://127.0.0.1:8788/` 导入可用账号，等待准备完成后重查 `/health`；`accounts_ready > 0` 才能测推理。 |
| 推理返回 `503`，错误为“该模型仅限 PRO 账号” | 当前账号为 Free，所选上游模型（如 `gpt-6-luna`、`gpt-6.1-sol`，对应 `workbuddy-cheap`、`workbuddy-sol`）带 `entitlement.required=standard`，仅限 PRO 账号。可改用 Free 可用模型（如 `deepseek-v4.1-flash`、`glm-5.3-flash`），或导入 PRO 账号；可通过 `/v1/models` 中模型的 `entitlement.required=standard` 判断。 |
| 端口 `8788` 被占用 | 用 `ss -ltnp '( sport = :8788 )'` 定位进程，不要盲杀其他服务。如需换端口，同步修改 s6 `run` 的 `--port` 以及 codex-shim 四个 `base_url`，再重启并复验。 |
| codex-shim 模型列表没有 `workbuddy-*` | 确认服务 `HOME=/config` 且修改的是 `/config/.codex-shim/models.json`，不是 `/root/.codex-shim/models.json`；校验 JSON 合法、`customModels` 中四条映射完整，然后执行 `codex-shim generate` 并重查 `/v1/models`。 |
| 客户端按 `[workbuddy-<slug>]` 前缀发请求但没有路由 | 确认完整 slug 存在于 `models.json`（例如 `workbuddy-deepseek-flash`）；不支持单独的 `[workbuddy]`。同一 session 的后续请求保持该路由，新的显式前缀可覆盖旧平台；未知 slug 返回 404。 |
| `s6-svstat` 显示服务未启动 | 检查 `/etc/s6-overlay/.../type`、`run` 权限和空注册文件；持久定义在容器重启后由 s6-overlay 加载。不要执行 `s6-rc-update` 扰动现有服务；若 `/run/service/svc-workbuddy2api` 存在，可用 `s6-svc -u` 拉起并查看状态。 |
| 第三方上游波动、额度或风控导致失败 | 该网关无 SLA，可能受上游风控、额度、账号状态或协议变化影响。优先使用测试账号，观察 `/health` 的 `accounts_ready`，固定版本并保留回滚备份，不要把 8788 暴露公网。 |
