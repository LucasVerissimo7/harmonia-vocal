import tempfile, unittest
from pathlib import Path
import numpy as np
import harmonia as h

SR = 22050
MELODIA = [60, 64, 67, 65, 69, 67, 64, 60]

def cantar(notas, dur=0.5):
    partes = []
    for m in notas:
        t = np.arange(int(SR * dur)) / SR
        f = 440 * 2 ** ((m - 69) / 12)
        s = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 8))
        env = np.minimum(1, np.minimum(t, dur - t) / 0.02)
        partes.append(0.25 * s * env)
    return np.concatenate(partes)

class Motor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        h.salvar_wav(cls.dir / "voz.wav", cantar(MELODIA), SR)
        cls.r = h.gerar(cls.dir / "voz.wav", cls.dir / "out")

    def test_notas(self):
        self.assertEqual([n[2] for n in self.r["notas"]], MELODIA)

    def test_tonalidade_em_dois_tons(self):
        for d, nome in ((0, "C maior"), (7, "G maior")):
            t, modo, _ = h.tonalidade(h.segmentar(h.detectar_f0(cantar([m + d for m in MELODIA]), SR)))
            self.assertEqual(f"{h.NOMES[t]} {modo}", nome)

    def test_harmonia_no_acorde_e_na_tessitura(self):
        for (_, _, lo, hi), parte in zip(h.VOZES, self.r["partes"]):
            for (ini, fim, *_), m in zip(self.r["notas"], parte):
                self.assertIn(m % 12, self.r["acordes"][int((ini + fim) / 4)]["notas"])
                self.assertTrue(lo <= m <= hi)

    def test_cinco_faixas_sincronizadas(self):
        tamanhos = {len(h.ler_wav(p)[0]) for p in (self.dir / "out").glob("Voz_*.wav")}
        self.assertEqual(tamanhos, {len(cantar(MELODIA))})
        self.assertEqual(len(list((self.dir / "out").glob("Voz_*.wav"))), 5)

    def test_altura_gerada(self):
        for i, nome in enumerate(v[0] for v in h.VOZES):
            x, sr = h.ler_wav(self.dir / "out" / f"{nome}.wav")
            f0 = h.detectar_f0(x, sr)
            erros = []
            for (ini, fim, *_), alvo in zip(self.r["notas"], self.r["partes"][i]):
                t = f0[int(ini * 100) + 8:int(fim * 100) - 8]
                erros.append(abs(h.midi_de(np.median(t[t > 0])) - alvo) if (t > 0).any() else 99)
            self.assertLess(np.median(erros), 0.4, f"{nome}: {np.round(erros, 2)}")

class VozReal(unittest.TestCase):
    def test_vibrato_e_voz_abaixo_do_tom(self):
        f = []
        for m in MELODIA:
            t = np.arange(int(SR * 0.8)) / SR
            f.append(440 * 2 ** ((m - 0.35 + 0.6 * np.sin(2 * np.pi * 5.5 * t) - 69) / 12))
        fase = 2 * np.pi * np.cumsum(np.concatenate(f)) / SR
        f0 = h.detectar_f0(0.2 * sum(np.sin(k * fase) / k for k in range(1, 8)), SR)
        self.assertEqual([n[2] for n in h.segmentar(f0)], MELODIA)
        self.assertAlmostEqual(h.afinacao(f0), -0.35, delta=0.1)

if __name__ == "__main__":
    unittest.main()
