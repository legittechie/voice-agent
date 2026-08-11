# Greek / Latin English under hf_alpha vs English voice

Latin text: `This is Greek English pronunciation. Please check the PM-Kisan portal and OTP status.`

Mixed text: `यह Greek English उच्चारण है।`

## Fair listen (8 kHz)

```bash
AB=spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/greek_english/pstn_8k
afplay "$AB/latin_force_hi.wav"          # English words forced through hf_alpha/hi
afplay "$AB/latin_prod_en.wav"           # same Latin with af_heart/en-us
afplay "$AB/mixed_greek_force_hi.wav"    # whole mixed line on Hindi voice
afplay "$AB/mixed_greek_script_split.wav"  # Devanagari=hi, "Greek English"=en voice
```
