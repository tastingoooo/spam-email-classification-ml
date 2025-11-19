# Project Context

## Purpose

物聯網應用與資料分析專案 - 專注於 IoT 設備數據收集、處理和分析的系統開發。

## Tech Stack

- Python（數據分析、機器學習）
- Node.js/JavaScript（IoT 設備通訊）
- React/HTML/CSS（前端儀表板）
- SQL/NoSQL 資料庫（數據存儲）
- MQTT/HTTP（IoT 通訊協議）
- Docker（容器化部署）

## Project Conventions

### Code Style

- Python：遵循 PEP 8 標準
- JavaScript：使用 ES6+ 語法
- 變數命名：snake_case (Python)、camelCase (JavaScript)
- 檔案命名：kebab-case
- 註解：中英文並用，重要邏輯必須註解

### Architecture Patterns

- 微服務架構：數據收集、處理、分析分離
- RESTful API 設計
- 事件驅動架構（MQTT 消息處理）
- MVC 模式（前端組件）

### Testing Strategy

- 單元測試：pytest (Python)、Jest (JavaScript)
- 整合測試：API 端點測試
- IoT 設備模擬測試
- 數據管道測試

### Git Workflow

- 使用 feature branch 工作流
- Commit 訊息格式：[類型] 簡短描述
- 類型：feat, fix, docs, style, refactor, test

## Domain Context

- IoT 設備：感測器數據收集（溫度、濕度、壓力等）
- 數據分析：即時監控、趨勢分析、異常檢測
- 使用者介面：即時儀表板、報表系統
- 通訊協議：MQTT、HTTP、WebSocket

## Important Constraints

- 即時性要求：數據延遲 < 5 秒
- 可擴展性：支援 1000+ IoT 設備
- 資料完整性：確保數據不丟失
- 安全性：設備認證、數據加密

## External Dependencies

- MQTT Broker（Eclipse Mosquitto）
- 時序資料庫（InfluxDB 或 TimescaleDB）
- 機器學習框架（scikit-learn, TensorFlow）
- 雲端服務（AWS IoT 或 Azure IoT）
