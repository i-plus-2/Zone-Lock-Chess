# 使用 Nginx 和 systemd 部署封域棋

目标入口为 `https://chess.example.com/chess/`。模板假定已有可用的 HTTPS 站点，Nginx 直接接收玩家连接，与 Node.js 运行在同一台 Linux 主机上。保留原站根路径和证书验证路径。两个应用共享浏览器同源权限，子路径不能提供独立域名的安全隔离。代理清除 Cookie，棋局认证使用 Authorization。

## 配置站点

首次配置时将 `deploy/.env.example` 复制为 `deploy/.env`，已有配置请直接编辑。实际参数和 `deploy/local/` 下的站点记录仅保存在本地。systemd 从 `/etc/zone-lock-chess.env` 读取参数，更新该文件后需要重启游戏服务。

- `PUBLIC_ORIGIN` 填写浏览器访问的来源，例如 `https://chess.example.com`，不带路径和末尾斜杠。下文的 Host 也要替换为实际主机名。
- `PORT` 与 `chess-location.conf` 中的 proxy_pass 端口及健康检查地址保持一致。Nginx 不读取此环境文件。
- 仅在可信代理覆盖 X-Real-IP 时启用 `TRUST_PROXY=1`。模板默认启用，Node 仅监听回环地址。
- 如需改变前缀，同步修改 Nginx 中的两个 location 及跳转目标，保留 proxy_pass 末尾斜杠。

## 生成发布包

在仓库根目录执行以下命令。发布包仅含 server.js 和公开文件，部署配置单独安装。

```sh
node --test server.test.js
node deploy/package.cjs
tar -tzf deploy/dist/zone-lock-chess.tar.gz
```

记录打包输出的 SHA-256，在目标机用 `sha256sum` 核对。重新打包后使用新的摘要。

## 正式部署顺序

1. 确认 3000 端口仍空闲，检查现有站点及 443 证书，记录 原站首页响应和服务状态。核对 `nginx -T` 中没有已有的 /chess/ 路由、同名限速区或上游配置冲突。备份站点配置的真实文件到 Nginx 加载目录以外。
2. 在 `/opt/zone-lock-chess/` 下安装已核验官方签名与摘要的 Node.js 24 对应主机架构的 Linux 运行时，使用 `node` 链接指向解压目录。核对 `/opt/zone-lock-chess/node/bin/node -v`。
3. 将核验后的包解压至新的 `releases/<版本>/`，用 `current` 链接指向该版本。目录归 root 管理，动态服务用户只需读取文件和遍历目录的权限。记录旧链接以便回退。
4. 先将本地 `deploy/.env` 以 root 所有、0600 权限安装至 `/etc/zone-lock-chess.env`。将服务文件以 root 所有、0644 权限安装至 `/etc/systemd/system/zone-lock-chess.service`。执行 `systemd-analyze verify /etc/systemd/system/zone-lock-chess.service`，成功后执行 `systemctl daemon-reload` 和 `systemctl start zone-lock-chess`。只允许监听 127.0.0.1:3000。运行下方本机检查，期望返回 ok 为 true。

```sh
curl -fsS -H 'Host: chess.example.com' -H 'X-Real-IP: 127.0.0.1' http://127.0.0.1:3000/health
```

5. 将 chess-limits.conf 安装到 `/etc/nginx/conf.d/`，将 chess-location.conf 安装到 `/etc/nginx/snippets/`。只在 目标站点的 HTTPS server 块加入 `include /etc/nginx/snippets/chess-location.conf;`。保留 proxy_pass 末尾斜杠以去掉 /chess/ 前缀。此模板假设 Nginx 直接接收玩家连接。
6. 执行 `nginx -t`，仅成功后执行 `systemctl reload nginx`。验证 /chess 跳转、/chess/ 首页、/chess/health、双浏览器联机及 AI 模型加载。复查原站首页、HTTPS、原站服务 和日志。全部通过后执行 `systemctl enable zone-lock-chess`。

## 回退

首次上线失败时，先撤销此次新增的 include 及限速配置，检查与备份的差异，保留其他人的并发修改。通过 `nginx -t` 后重载，确认原站正常，再执行 `systemctl disable --now zone-lock-chess`。若只更新游戏版本，将 current 切回上次发布目录并重启游戏服务。重启会清空内存房间。
