# Harmonia Vocal

Gera 5 faixas vocais (original + 4 harmonias) a partir de uma voz solo.

## Estado atual: etapa 1, motor musical
Feito: F0 (YIN), notas, tonalidade, acordes estimados, arranjo de 4 vozes,
transposição TD-PSOLA, 5 WAVs, ZIP e testes.

A fazer: API FastAPI e Docker; app Android (Kotlin/Compose): gravação, importação,
estúdio multifaixas, biblioteca e exportação; MP3; instrumental; ajustes manuais; APK.

## Executar (Python 3.10+)
    cd audio-engine
    pip install -r requirements.txt
    python harmonia.py minha_voz.wav --saida resultado
    python -m unittest -v

## Limitações
- Entrada: WAV PCM 16/24 bits, voz solo, sem acompanhamento.
- Testado só com voz sintética; a qualidade com voz real ainda precisa ser avaliada.
- Um acorde a cada `--janela` segundos, só acordes do tom (sem modulações).
- A tonalidade pode confundir relativas (ex.: Dó maior e Lá menor).
- Saída mono, 16 bits, na taxa de amostragem da entrada.
- Lento em músicas longas (ainda não otimizado).
