"""Motor do Harmonia Vocal: analisa uma voz (WAV) e gera 4 harmonias."""
import argparse, json, wave, zipfile
from pathlib import Path
import numpy as np

NOMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAIOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MENOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
# (arquivo, direção, nota MIDI mínima, nota MIDI máxima)
VOZES = [("Voz_02", 1, 55, 81), ("Voz_03", -1, 50, 72),
         ("Voz_04", -1, 45, 67), ("Voz_05", -1, 40, 62)]

def ler_wav(caminho):
    with wave.open(str(caminho)) as w:
        largura, canais, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
        bruto = w.readframes(w.getnframes())
    if largura == 2:
        x = np.frombuffer(bruto, "<i2") / 32768
    elif largura == 3:
        b = np.frombuffer(bruto, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16
        x = np.where(v >= 1 << 23, v - (1 << 24), v) / (1 << 23)
    else:
        raise ValueError("Use WAV PCM de 16 ou 24 bits")
    return x.reshape(-1, canais).mean(axis=1), sr

def salvar_wav(caminho, x, sr):
    with wave.open(str(caminho), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

def detectar_f0(x, sr, fmin=70, fmax=900):
    """YIN: devolve F0 a cada 10 ms (0 = pausa ou som sem altura)."""
    passo, tmax, tmin, n = sr // 100, int(sr / fmin), int(sr / fmax), 1024
    ext = np.pad(x, (n // 2, n + tmax))
    f0 = np.zeros(len(x) // passo + 1)
    for i in range(len(f0)):
        q = ext[i * passo:i * passo + n + tmax]
        if np.sqrt(np.mean(q[:n] ** 2)) < 0.01:
            continue
        d = np.array([np.sum((q[:n] - q[t:t + n]) ** 2) for t in range(tmax)])
        c = np.ones(tmax)
        c[1:] = d[1:] * np.arange(1, tmax) / np.maximum(np.cumsum(d[1:]), 1e-12)
        baixos = np.where(c[tmin:] < 0.15)[0]
        if not len(baixos):
            continue
        t = baixos[0] + tmin
        while t + 1 < tmax and c[t + 1] < c[t]:
            t += 1
        if t + 1 < tmax:
            a, b, z = c[t - 1], c[t], c[t + 1]
            t += 0.5 * (a - z) / (a - 2 * b + z + 1e-12)
        f0[i] = sr / t
    return f0

def midi_de(f):
    return 69 + 12 * np.log2(f / 440)

def suavizar(f0):
    """Altura em MIDI com a mediana de 190 ms: cerca de um ciclo de vibrato."""
    m = np.where(f0 > 0, midi_de(np.maximum(f0, 1)), np.nan)
    y = m.copy()
    for i in np.where(f0 > 0)[0]:
        a, b = i, i + 1
        while a > max(0, i - 9) and f0[a - 1] > 0:
            a -= 1
        while b < min(len(f0), i + 10) and f0[b] > 0:
            b += 1
        y[i] = np.median(m[a:b])
    return y

def afinacao(f0):
    """Quanto o cantor está acima ou abaixo de A=440, em semitons."""
    m = suavizar(f0)[f0 > 0]
    return float(np.angle(np.mean(np.exp(2j * np.pi * m))) / (2 * np.pi)) if len(m) else 0.0

def segmentar(f0):
    """Agrupa quadros em notas: (início, fim, midi, altura mediana em Hz)."""
    m = suavizar(f0) - afinacao(f0)
    notas, ini = [], 0
    for i in range(1, len(m) + 1):
        if i < len(m) and not np.isnan(m[ini]) and abs(m[i] - np.median(m[ini:i])) <= 0.7:
            continue
        if not np.isnan(m[ini]) and i - ini >= 8:
            nota = int(round(float(np.median(m[ini:i]))))
            hz = float(np.median(f0[ini:i]))
            if notas and notas[-1][2] == nota and ini / 100 - notas[-1][1] < 0.05:
                antes = notas.pop()
                notas.append((antes[0], i / 100, nota, (antes[3] + hz) / 2))
            else:
                notas.append((ini / 100, i / 100, nota, hz))
        ini = i
    return notas

def tonalidade(notas):
    h = np.zeros(12)
    for ini, fim, m, _ in notas:
        h[m % 12] += fim - ini
    r = sorted(((np.corrcoef(np.roll(p, t), h)[0, 1], t, modo)
                for modo, p in (("maior", MAIOR), ("menor", MENOR)) for t in range(12)), reverse=True)
    return r[0][1], r[0][2], round(float(r[0][0] - r[1][0]), 3)

def acordes_do_tom(tonica, modo):
    escala = [0, 2, 4, 5, 7, 9, 11] if modo == "maior" else [0, 2, 3, 5, 7, 8, 10]
    lista = []
    for g in range(7):
        pcs = [(tonica + escala[(g + k) % 7]) % 12 for k in (0, 2, 4)]
        if modo == "menor" and g == 4:
            pcs[1] = (pcs[1] + 1) % 12  # dominante maior
        lista.append(pcs)
    return lista

def nome_acorde(pcs):
    terca, quinta = (pcs[1] - pcs[0]) % 12, (pcs[2] - pcs[0]) % 12
    return NOMES[pcs[0]] + ("°" if quinta == 6 else "m" if terca == 3 else "")

def estimar_acordes(notas, tonica, modo, janela, duracao):
    bonus = {0: 0.15, 3: 0.08, 4: 0.08}
    saida = []
    for k in range(int(np.ceil(duracao / janela))):
        a, b = k * janela, (k + 1) * janela
        pesos = [(m % 12, max(0, min(f, b) - max(i, a))) for i, f, m, _ in notas]
        total = sum(p for _, p in pesos)
        def nota(item):
            g, pcs = item
            cobre = sum(p for pc, p in pesos if pc in pcs) / total if total else 0
            return cobre + bonus.get(g, 0)
        g, pcs = max(enumerate(acordes_do_tom(tonica, modo)), key=nota)
        conf = sum(p for pc, p in pesos if pc in pcs) / total if total else 0
        saida.append({"inicio": a, "fim": b, "acorde": nome_acorde(pcs), "notas": pcs, "confianca": round(conf, 2)})
    return saida

def arranjar(notas, acordes, janela):
    """Escolhe, nota a nota, um som do acorde para cada voz."""
    partes, anterior = [[] for _ in VOZES], [None] * len(VOZES)
    for ini, fim, m, _ in notas:
        pcs = acordes[min(int((ini + fim) / 2 / janela), len(acordes) - 1)]["notas"]
        usadas, teto = [m], m
        for v, (_, sentido, lo, hi) in enumerate(VOZES):
            todas = [c for c in range(lo, hi + 1) if c % 12 in pcs]
            boas = [c for c in todas if (c > m if sentido > 0 else c < teto)]
            def custo(c):
                salto = abs(c - anterior[v]) if anterior[v] else 0
                repetida = sum(c % 12 == u % 12 for u in usadas)
                return salto + 0.6 * abs(c - m) + 3 * repetida + 20 * (c in usadas)
            c = min(boas or todas, key=custo)
            partes[v].append(c); anterior[v] = c; usadas.append(c)
            if sentido < 0:
                teto = min(teto, c)
    return partes

def transpor(x, sr, f0, notas, alvos):
    """TD-PSOLA: muda a altura sem mudar duração, preservando os formantes."""
    passo = sr // 100
    razao, desvio = np.ones(len(f0)), afinacao(f0)
    for k, ((ini, _, _, hz), alvo) in enumerate(zip(notas, alvos)):
        a = 0 if k == 0 else round(ini * 100)
        b = round(notas[k + 1][0] * 100) if k + 1 < len(notas) else len(f0)
        razao[a:b] = 440 * 2 ** ((alvo + desvio - 69) / 12) / hz
    marcas, p = [], 0
    while p < len(x):
        q = min(p // passo, len(f0) - 1)
        T = int(sr / f0[q]) if f0[q] > 0 else passo
        if f0[q] > 0:
            a = max(0, p - T // 5)
            trecho = x[a:p + T // 5 + 1]
            p_real = a + int(np.argmax(trecho))
        else:
            p_real = p
        marcas.append((p_real, T))
        p = max(p_real + T, p + T // 2)
    pos = np.array([m[0] for m in marcas])
    y, peso, s = np.zeros(len(x)), np.zeros(len(x)), 0.0
    while s < len(x):
        k = int(np.argmin(np.abs(pos - s)))
        p, T = marcas[k]
        c, q = int(s), min(int(s) // passo, len(f0) - 1)
        esq, dir_ = min(T, p, c), min(T, len(x) - p, len(x) - c)
        if dir_ + esq > 0:
            janela = np.hanning(2 * T + 1)[T - esq:T + dir_]
            y[c - esq:c + dir_] += x[p - esq:p + dir_] * janela
            peso[c - esq:c + dir_] += janela
        s += T / (razao[q] if f0[q] > 0 else 1)
    return y / np.maximum(peso, 0.5)

def gerar(entrada, pasta, janela=2.0):
    x, sr = ler_wav(entrada)
    f0 = detectar_f0(x, sr)
    notas = segmentar(f0)
    if not notas:
        raise ValueError("Nenhuma nota cantada foi detectada")
    tonica, modo, conf = tonalidade(notas)
    acordes = estimar_acordes(notas, tonica, modo, janela, len(x) / sr)
    partes = arranjar(notas, acordes, janela)
    pasta = Path(pasta); pasta.mkdir(parents=True, exist_ok=True)
    arquivos = [pasta / "Voz_01_Principal.wav"] + [pasta / f"{v[0]}.wav" for v in VOZES]
    salvar_wav(arquivos[0], x, sr)
    for arq, alvos in zip(arquivos[1:], partes):
        salvar_wav(arq, transpor(x, sr, f0, notas, alvos), sr)
    relatorio = {"tonalidade": f"{NOMES[tonica]} {modo}", "margem_tonalidade": conf,
                 "aviso": "Tonalidade e acordes são estimativas a partir da melodia.",
                 "acordes": acordes, "notas": notas, "partes": partes}
    (pasta / "analise.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=1), encoding="utf-8")
    with zipfile.ZipFile(pasta / "Vozes.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for arq in arquivos:
            z.write(arq, arq.name)
    return relatorio

if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Gera 5 vozes a partir de um WAV de voz solo")
    a.add_argument("entrada"); a.add_argument("--saida", default="saida")
    a.add_argument("--janela", type=float, default=2.0, help="duração de cada acorde em segundos")
    o = a.parse_args()
    r = gerar(o.entrada, o.saida, o.janela)
    print("Tonalidade estimada:", r["tonalidade"])
    print("Acordes:", " | ".join(c["acorde"] for c in r["acordes"]))
