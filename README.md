# Pharmacy assistant (Arabic Telegram bot)

Customers ask about hair and skin products on Telegram before they visit the pharmacy.
The assistant answers in Arabic, using only the pharmacy's product list and instructions. Sensitive or unclear
questions wait for the pharmacist, who answers them later from Telegram.

> The products in `data/products_sample.csv` are invented, for the demo only.

## Set up

1. Install (Python 3.10):

   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in:
   - `GOOGLE_API_KEY` from <https://aistudio.google.com/apikey>
   - `TELEGRAM_BOT_TOKEN` from [@BotFather](https://t.me/BotFather) (`/newbot`)

3. Start the bot. The first start downloads the search model (about 500 MB).

   ```powershell
   .\.venv\Scripts\python.exe -m pharmacy_bot.bot
   ```

4. From the pharmacist's Telegram, send `/id` to the bot. Put the number in `.env` as
   `PHARMACIST_CHAT_ID`, then stop the bot (Ctrl+C) and start it again.

The bot answers only while this program is running.

## The pharmacy's files

| File | What it holds | Set in `.env` |
|---|---|---|
| `data/products.xlsx` | Names and prices, and columns for the missing details | `PRODUCTS_FILE` |
| `data/routines.xlsx` | The pharmacist's instructions for using products together | `ROUTINES_FILE` |

Both files are the pharmacy's own, so `.gitignore` keeps them out of GitHub. A downloaded copy of
the project uses the sample products.

Edit them in Excel, save, and restart the bot. After a change, all chats start again, so nobody gets an
old price from an earlier conversation. In the products file, only the name and description columns must
exist, and their cells may be empty. The bot does not read the last column of `routines.xlsx`, which
holds notes for the pharmacist (vitamins, injections, derma roller).

## Commands

| Who | Command | What it does |
|---|---|---|
| Everyone | `/start`, `/new`, `/id` | Introduction, forget the conversation, show the chat number |
| Pharmacist | `/pending` | The waiting questions. The same question in different words is shown once |
| Pharmacist | Reply to a question | Sends the answer to every customer who asked it |
| Pharmacist | `/unsave 12` | Stop reusing the answer to question 12 |
| Pharmacist | `/test ...` | Ask the assistant as a customer |

The pharmacist is also reminded every 5 hours (`REMINDER_HOURS`) if questions are waiting.

**Repeated questions** are combined by the model when `/pending` is opened. Questions that the safety
rules mark as sensitive are never combined, because the answer depends on the person.

## How it works

```
customer message
   -> safety.py      pregnancy, allergy, disease...?  -> pharmacist's list
   -> assistant.py   agent + memory, calls the search tool
        -> search.py   finds the closest products, instructions and saved answers
   -> chains.py      output parser turns the answer into fixed fields
   -> assistant.py   are the sources real?  no -> pharmacist's list
   -> customer

pharmacist's answer -> customer -> saved for reuse, if it suits everyone
```

| Phase | File | Course topic |
|---|---|---|
| 1. Product list | `catalog.py`, `routines.py` | Loading documents |
| 2. Search | `search.py` | RAG, Hugging Face embeddings, multi-document retrieval |
| 3. Prompts and parsing | `chains.py` | Prompt engineering, output parser, chains |
| 4. Agent | `assistant.py`, `safety.py` | Agent, tools, memory |
| 5. Pharmacist's list | `questions.py` | - |
| 6. Telegram | `bot.py` | - |

**Why no fine-tuning?** Products, prices and stock change. With RAG, a new file is enough; a
fine-tuned model would need training again, and could still invent facts.

**Warnings** are copied word for word from the two files by the code, not written by the model.

**How invented answers are limited:** the model must name the search results it used. If one of them
was not really returned by the search, the question goes to the pharmacist. This checks the sources,
not every word, so a wrong detail about a real product is still possible.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
```

These need no keys. To check the real model's Arabic answers on 21 fixed questions, and the combining of repeated questions (about 3 minutes,
because of the free limits):

```powershell
.\.venv\Scripts\python.exe -m pharmacy_bot.evaluate
```

The same check with the pharmacy's own products and instructions:

```powershell
.\.venv\Scripts\python.exe -m pharmacy_bot.evaluate real
```

To chat without Telegram:

```powershell
.\.venv\Scripts\python.exe -m pharmacy_bot.chat
```

## Limits

- It is a student prototype. It does not replace a pharmacist's advice.
- The free Gemini plan has daily limits, and Google may use free-plan messages to improve its products.
- Chats and questions are stored unencrypted in `storage/`. `/new` deletes a customer's chat memory,
  but not questions already sent to the pharmacist.
