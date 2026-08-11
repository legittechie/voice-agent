# Language stability — live dial checklist

After `python3 scripts/start_bot.py --restart`:

1. **Start Hindi** — greet; agent replies in Devanagari (default).
2. **Loanwords** — say “PM-Kisan OTP status”; agent stays Hindi; hear टाइम/स्कीम/पीएम-style phonetics, not English-voice inserts.
3. **No flip on one English sentence** — one clear English question while still in Hindi session → still Hindi (streak &lt; 2).
4. **Sustained English** — two clear English-only turns → switches to English.
5. **Explicit Hindi** — “हिंदी में बोलो” → back to Hindi.
6. Logs: `lang_manager … action=…` and `tts_normalize … leftover_latin=[]` (ideally empty on Hindi).

Offline: `PYTHONPATH=src .venv/bin/python -c "from voice_agent.verify_language_stability import main; raise SystemExit(main())"`
