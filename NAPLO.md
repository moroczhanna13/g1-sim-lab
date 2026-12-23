# Fejlesztési napló

## 2026.12.21.

- MuJoCo környezet telepítése, ismerkedés a szimulációval
- MuJoCo tutorial Colab-ban
- eldőlési teszt és grafikon generálása
- videó készítése

## 2026.12.23.

- Saját PD-szabályozó tesztelése: kis kp-nél kb. 2 mp után eldől, mert nem húzza vissza eléggé az ízületet, túl nagy kd-val pedig beremeg a test és összerogy
- kísérletezés különböző testtartás-átmenetekkel: ha lassabb az átmenet, kisebb a nyomaték (11 Nm), azonnali ugrásnál magasabb (139 Nm), jobban terheli a motort és az áttételeket
- bokastratégia eldőlés ellen: egyensúlyozó nélkül a robot 0,34 m/s-ig áll meg, bokastratégiával 0,38 m/s-ig bírja, 0,4-nél eldől (A javulás azért kicsi, mert a boka csak akkora nyomatékot tud átadni, amekkorát a talp mérete enged)
- a robot egyik karja egy előre meghatározott ponthoz nyúl: ha a pontot eléri, akkor hiba nélkül eléri, de ha túl messze van elesik
- saját Gymnasium-környezet kialakítása: a környezet átmegy a check_env ellenőrzésen; nulla akcióval (vagyis ha csak az alapállást tartja) 5 epizódból 3-at végigáll, a nagyobb lökéseknél eldől; véletlen akciókkal minden epizódban kb. 1 másodpercen belül eldől. A jelenlegi jutalomfüggvény csak azt nézi, hogy a robot áll-e, azt nem veszi figyelembe, hogy elmozdult-e