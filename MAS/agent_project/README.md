# Northwind Multi-Agent Customer Support System

A multi-agent AI system built with LangGraph that provides customer support for the Northwind trading company database. The system uses a supervisor architecture to coordinate between specialized subagents for handling customer queries about products, orders, and order management.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      SUPERVISOR                              │
│         (Routes queries to appropriate subagent)             │
└─────────────────┬───────────────────────┬───────────────────┘
                  │                       │
                  ▼                       ▼
┌─────────────────────────┐   ┌─────────────────────────────┐
│     INFO SUBAGENT       │   │      ORDER SUBAGENT         │
│  (Read-only queries)    │   │  (Create/Cancel orders)     │
│                         │   │                             │
│  • Product categories   │   │  • Create new orders        │
│  • Customer details     │   │  • Cancel existing orders   │
│  • Order tracking       │   │  • Human-in-the-Loop (HITL) │
│  • Order history        │   │                             │
└─────────────────────────┘   └─────────────────────────────┘
```

## 📁 Project Structure

```
agent_project/
├── .env                       # API Keys, Database URL
├── main.py                    # Entry point (Runs the supervisor)
├── README.md                  # This file
└── src/
    ├── __init__.py
    │
    ├── core/                  # 🏗️ INFRASTRUCTURE
    │   ├── __init__.py
    │   ├── state.py           # Shared State schema
    │   ├── database.py        # SQLAlchemy engine setup
    │   ├── llm.py             # LLM Model initialization
    │   └── memory.py          # Checkpointer & In-memory Store
    │
    ├── tools.py               # 🛠️ ALL TOOLS (Info + Modifying)
    ├── prompts.py             # 📝 ALL PROMPTS (Supervisor + Subagents)
    │
    └── agents/                # 🤖 AGENT LOGIC
        ├── __init__.py
        ├── info_agent.py      # Info Subagent Graph
        ├── order_agent.py     # Order Subagent Graph (with HITL)
        └── supervisor.py      # Supervisor Graph
```

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- OpenAI API key
- Northwind SQLite database (`northwind.db`)

### Installation

1. **Clone/navigate to the project directory:**
   ```bash
   cd agent_project
   ```

2. **Install dependencies:**
   ```bash
   pip install langchain langchain-openai langgraph langgraph-supervisor python-dotenv sqlalchemy pandas
   ```

3. **Set up environment variables:**
   
   Edit the `.env` file with your credentials:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   DATABASE_PATH=northwind.db
   ```

4. **Place the Northwind database:**
   
   Copy `northwind.db` to the project root directory (same level as `main.py`).

### Running the Application

**Simple mode** (shows only final responses):
```bash
python main.py --customer VINET
```

**Detailed mode** (shows step-by-step agent execution):
```bash
python main.py --customer VINET --mode detailed
```

**Preserve memory across sessions:**
```bash
python main.py --customer VINET --keep-memory
```

### Command Line Options

| Option | Short | Description |
|--------|-------|-------------|
| `--customer` | `-c` | Customer ID (default: VINET) |
| `--mode` | `-m` | Output mode: `simple` or `detailed` |
| `--thread` | `-t` | Thread ID for conversation context |
| `--keep-memory` | `-k` | Preserve memory after exiting |

## 🛠️ Available Tools

### Info Tools (Read-only)

| Tool | Description |
|------|-------------|
| `get_categories_products` | Get products by category (with fuzzy matching) |
| `check_product` | Check if a product exists |
| `get_customer_details` | Get customer information |
| `get_last_three_orders` | Get recent orders for a customer |
| `get_order_details` | Get detailed order information |
| `get_order_tracking` | Get shipper and supplier info for an order |

### Modifying Tools (With Human Confirmation)

| Tool | Description |
|------|-------------|
| `create_order_for_customer` | Create a new order for a customer |
| `cancel_order` | Cancel an existing order |

## 🧠 Memory System

The system uses two types of memory:

1. **Short-term Memory (Checkpointer)**
   - Maintains conversation history within a session
   - Tracked by `thread_id`

2. **Long-term Memory (InMemoryStore)**
   - Stores user preferences and customer details
   - Persists across conversation turns

### Memory Cleanup

By default, memory is cleared when the user exits:
```
👋 Goodbye!
🗑️  Cleared long-term memory for customer: VINET
🗑️  Cleared conversation history for thread: abc123...
```

Use `--keep-memory` to preserve memory for future sessions.

## 💬 Example Conversations

```
You: What products do you have in the beverages category?

🤖 Agent: Here are the products in the Beverages category:
1. Chai - $18.00 (39 in stock)
2. Chang - $19.00 (17 in stock)
...

You: Show me my last 3 orders

🤖 Agent: Here are your last 3 orders:
1. Order #10248 - Shipped on 1996-07-16
2. Order #10274 - Shipped on 1996-08-06
...

You: Create a new order for me

🤖 Agent: I'll create a new order for you. The system will ask for confirmation before proceeding.
[CONFIRMATION REQUIRED - Tool execution paused]
Proceed? (yes/y to confirm, no/n to cancel): 
```

## 🔒 Human-in-the-Loop (HITL)

The Order Subagent uses `interrupt_before` to pause before executing any modifying operations:

- **Order Creation**: Pauses for confirmation before creating
- **Order Cancellation**: Pauses for confirmation before deleting

This ensures no accidental modifications to the database.

## 📝 Customization

### Adding New Tools

1. Add your tool function to `src/tools.py`
2. Add it to the appropriate tool list (`info_tools` or `modifying_tools`)
3. Update the prompts in `src/prompts.py` if needed

### Modifying Prompts

Edit the prompts in `src/prompts.py`:
- `generate_info_agent_prompt()` - Info subagent behavior
- `MODIFYING_SUBAGENT_PROMPT` - Order subagent behavior
- `SUPERVISOR_PROMPT` - Supervisor routing logic

## 🐛 Troubleshooting

**Database not found:**
```
FileNotFoundError: Northwind database not found at northwind.db
```
→ Ensure `northwind.db` is in the project root or update `DATABASE_PATH` in `.env`

**API key error:**
```
AuthenticationError: Invalid API key
```
→ Check your `OPENAI_API_KEY` in the `.env` file

**Import errors:**
```
ModuleNotFoundError: No module named 'langgraph_supervisor'
```
→ Install missing dependencies: `pip install langgraph-supervisor`

## 📄 License

This project is for educational and demonstration purposes.

## 🙏 Acknowledgments

- Built with [LangGraph](https://github.com/langchain-ai/langgraph)
- Uses the [Northwind Database](https://github.com/jpwhite3/northwind-SQLite3) sample data

