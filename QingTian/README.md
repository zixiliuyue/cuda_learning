# QingTian（擎天）GPU 算力调度平台

一个面向多 GPU 节点集群的算力纳管、两阶段任务调度、资源防超卖、DAG 工作流编排、云原生 Operator 对接与可观测一体化平台。

- **前端控制台**：Vue 3.5 + Vite 5 + Pinia + Arco Design + Vue Flow + `vue-i18n`（中英国际化）
- **后端 & Agent & Operator**：Go 1.26（`controller-runtime` + `volcano.sh/apis`）
- **存储与消息**：MongoDB（元数据真相源）+ Redis（缓存/优先级队列/锁/心跳）+ NSQ（异步分发）+ MinIO（数据集/产物）
- **安全与可观测**：JWT + RBAC + OIDC SSO + Prometheus Metrics + Distributed Tracing

> 设计演进与专项文档见 [plan.md](./plan.md) 及 [docs/](./docs/) 目录（含工作流调度设计、业务/前端优化执行文档等）。

---

## 目录结构

```text
QingTian/
├── cmd/                       # 4 个可执行服务入口
│   ├── apiserver/             # 控制面 REST API 与鉴权/SSO 服务
│   ├── scheduler/             # 两阶段调度器（Filter + Score / 分片 / 周期调度）
│   ├── agent/                 # GPU 节点数据面 Agent（心跳 / 执行 / 日志流 / Web Terminal）
│   └── operator/              # Kubernetes Operator 控制器（CRD + Volcano 批调度对接）
├── internal/                  # 23 个核心业务与基础设施包
│   ├── api/ · auth/           # HTTP Handler、路由、JWT/RBAC、OIDC SSO
│   ├── domain/ · service/     # 领域模型、任务状态机、用户/项目/节点/任务/工作流/计量服务
│   ├── scheduler/ · ledger/   # Filter+Score 调度算法、标签污点与 GPU 账本（防超卖）
│   ├── operator/ · k8s/       # Kubernetes Operator 调谐与 Volcano 资源封装
│   ├── autoscaling/           # 节点弹性伸缩与闲置 GPU 节点自动回收
│   ├── agent/ · logstream/    # 节点执行器、实时日志流与 Web Terminal 通道
│   ├── datamanager/ · imagemanager/  # 数据集与容器镜像管理
│   ├── repository/ · cache/ · mq/ · storage/  # MongoDB / Redis / NSQ / MinIO 抽象（含内存单测实现）
│   ├── metrics/ · tracing/ · notify/ · logger/ · config/ · bootstrap/  # 可观测、告警与启动装配
├── pkg/                       # 通用工具包（idgen / apperr / httpx）
├── configs/                   # apiserver / scheduler / agent 配置示例
├── docs/                      # 专项设计与优化执行文档（5 篇）
└── web/                       # Vue 3 + Arco Design 前端控制台（12 个页面视图）
```

---

## 核心能力与架构要点

- **控制面 / 数据面分离**：无状态 Go 控制面负责调度决策与状态机收敛，节点 Agent 与 K8s Operator 负责任务落地执行。
- **两阶段调度与防超卖**：`Filter + Score` 支持节点标签/污点亲和、周期 Cron 与分片调度；GPU 资源账本原子扣减并在调度失败时自动回滚。
- **DAG 工作流编排**：前端集成 Vue Flow 可视化编辑器（`WorkflowEditor` / `WorkflowList` / `WorkflowRunDetail`），支持多节点依赖编排与运行诊断。
- **云原生与企业级特性**：支持 K8s Operator & Volcano 批调度、OIDC SSO 单点登录、多租户项目空间与算力计量（`Metering`）、闲置节点自动回收（`autoscaling`）、节点一键安装脚本与 Web Terminal。
- **接口抽象 + 零依赖单测**：存储/缓存/消息/对象存储全部接口化，提供内存实现与真实实现，无需外部中间件即可跑通 `go test -race ./...` 全闭环验证。

---

## 前端控制台页面（`web/src/views/`）

`Dashboard`（算力大盘）· `Nodes`（节点与终端）· `Tasks`（任务与模板）· `Projects`（多租户项目）· `ScheduleManagement`（周期/分片调度）· `WorkflowList` / `WorkflowEditor` / `WorkflowRunDetail`（DAG 工作流）· `Metering`（算力计量）· `Login` / `Register`（含 OIDC SSO）· `Layout`（全局导航与国际化）。

---

## 构建与测试

### 后端（Go 1.26）

```bash
# 编译全部入口与包
go build ./...

# 运行单元测试与竞态检测（使用内存实现，无需外部中间件）
go test -race ./...

# 静态检查与依赖完整性校验
go mod verify
go vet ./...
```

### 前端（Node 20+）

```bash
cd web
npm ci
npm run dev      # 开发模式（默认代理 /api 到 http://localhost:8080）
npm run build    # 生产构建
```

---

## 本地运行（需先启动 MongoDB / Redis / NSQ / MinIO）

```bash
# 1. 启动控制面 API 服务
go run ./cmd/apiserver -config configs/apiserver.yaml

# 2. 启动调度器
go run ./cmd/scheduler -config configs/scheduler.yaml

# 3. 在 GPU 节点启动 Agent
go run ./cmd/agent -config configs/agent.yaml

# 4. （可选）启动 Kubernetes Operator
go run ./cmd/operator
```

常用环境变量覆盖：`QT_MONGO_URI`、`QT_REDIS_ADDR`、`QT_NSQD_ADDR`、`QT_MINIO_ENDPOINT`、`QT_JWT_SECRET`、`QT_AGENT_TOKEN`。

---

## 安全说明

生产部署前请务必：

- **JWT 密钥**：通过 `QT_JWT_SECRET` 注入强随机密钥（`openssl rand -hex 32`）；检测到默认占位密钥时服务拒绝启动（仅本地开发可设 `QT_ALLOW_INSECURE_DEFAULTS=1`）。
- **对象存储凭证**：通过 `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` 覆盖默认值。
- **Agent 认证**：配置 `QT_AGENT_TOKEN`，注册与心跳需携带 `Authorization: Bearer <token>`。
- **执行隔离**：生产环境通过容器运行时（`nvidia-container-runtime`）隔离任务命令。
- **密钥防泄漏**：提交前运行 `bash scripts/check-secrets.sh --all`（CI 同步执行 `check-secrets` 与 `gitleaks`）。
