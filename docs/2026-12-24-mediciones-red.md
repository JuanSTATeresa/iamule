# Primeras mediciones de la red (2026-12-24)

## Objetivo

Que un modelo repartido entre varias gráficas rinda lo más cerca posible de una sola gráfica con el modelo entero, y saber dónde se va el tiempo. Las medidas se sacan de preguntas propias; no hace falta pantalla en la app ni compartir datos entre PC.

## Red medida

IAMule 0.12.2, Qwen3.5-9B-Q4_K_M, dos PC por internet:

| PC | Qué aporta | Tiempo por capa anunciado | Latencia |
|---|---|---|---|
| Casa (gráfica NVIDIA) | capas 0 a 32 (el modelo entero) | 0,9 ms | 12-15 ms desde el otro PC |
| Trabajo (solo CPU; la gráfica integrada no se usa) | capas 0 a 14 | 6,6 ms (entre 6,6 y 9,2 según el momento) | — |

## Medidas

Camino normal de la app (API local, modelo «auto», 32 tokens de entrada, 120 de salida, sin caché), con una compilación en marcha en el PC del trabajo:

| Prueba | Hasta la primera palabra | Tokens por segundo | Total |
|---|---|---|---|
| 1 | 0,57 s | 31,6 | 4,34 s |
| 2 | 0,19 s | 33,3 | 3,77 s |
| 3 | 0,20 s | 32,8 | 3,84 s |

Coordinando el PC del trabajo (`iamule ask --local`, con identidad temporal), con las 32 capas en el de casa: **120 tokens en 22,8 s (5,26 tok/s)**, un nodo en la cadena y sin borrador («Drafting with nothing»).

Con `--local` la cifra incluye lo que hace el propio comando; no es el mismo cronómetro que el de la tabla.

## Medido por nodo (24-12, tarde)

`iamule ask --local --measure`, Qwen3.5-9B, 28 tokens de entrada y 60 de salida, sin compilaciones de fondo. Coordina el PC del trabajo y el de casa calcula las 32 capas. Medianas por palabra generada; «este PC» es la media de todo lo que hace el coordinador.

| Prueba | Cálculo en casa | Red | Este PC | Latencia en ese momento | Tokens por segundo |
|---|---|---|---|---|---|
| 1 | 45,4 ms | 62,6 ms | 40 ms | 54 ms | 4,90 |
| 2 | 47,8 ms | 54,7 ms | 36 ms | 80 ms | 5,30 |
| 3 | 36,7 ms | 53,5 ms | 33 ms | 18,5 ms | 6,16 |

- **La red es lo que más pesa**, no este PC. La resta de abajo le atribuía unos 150 ms al primer y último paso en CPU: son 33-40.
- En la prueba 3 la red cuesta unas tres veces la latencia. Una parte ya se sabe: cada petición abre un canal y espera a que el otro nodo acepte el protocolo antes de enviar los datos, así que paga un viaje de ida y vuelta de más por palabra y por nodo.

### Enviar los datos junto con la propuesta (`V1Lazy` de libp2p)

- **Dos nodos en un PC con 20 ms de latencia fija:** de 42 a 21 ms por petición, con mensajes de hasta 10 KB. Con 32 KB, de 64-79 a 50-53 ms.
- **Contra el PC de casa, con conexión directa:** la red baja de 45,1 / 45,7 / 46,4 ms a 31,4 / 30,3 / 34,1 ms por palabra. La velocidad pasa de 6,14 / 6,98 / 5,69 a 8,49 / 8,00 / 6,10 tokens por segundo, con mucha variación.
- **No se puede activar para todo:** se pierden los mensajes que no esperan respuesta (anuncios en la red pública, avisos de dirección nueva) y fallan tres tests de `internet.rs`.
- **Hecho:** solo para las peticiones de capas y de expertos (`Config::with_lazy_protocols`, en `vendor/libp2p-swarm`). Test `a_stage_call_costs_one_round_trip`: con 200 ms de latencia, 409 ms sin el cambio; con él pasa el límite de 320 ms. Contra el PC de casa, la red baja de 47,2 / 50,0 / 50,9 a 37,7 / 38,4 / 34,0 ms por palabra; la velocidad (6,96 / 6,90 / 6,59 frente a 6,78 / 6,93 / 7,54 tokens por segundo) no es fiable, porque había una compilación en marcha.
- **Quién lo nota:** basta con que lo tenga el nodo que pregunta; los demás no necesitan actualizarse.
- **Al medir:** si hay un nodo abierto en el PC, `ask --local` pasa por él y mide la versión de ese nodo. Para conectar directo: `IAMULE_P2P_PORT=1`, `--no-mdns` y `--peer <dirección>`.
- Con un solo nodo en la cadena no se ve todavía la pérdida por repartir.

## Lo que se dedujo antes de medir (corregido arriba)

- En el camino normal, probablemente genera entero el PC de casa: es demasiado rápido para pasar por las capas del PC lento. La medida no lo demuestra.
- Coordinando el PC sin gráfica, de unos 190 ms por token, unos 29 ms serían cálculo en casa y 12 ms red; el resto, unos 150 ms, se iría en el primer y último paso del modelo en CPU. Es una resta sobre tiempos anunciados, no una medida.
- El informe del 28-nov daba 69-72 tok/s con Qwen3.5-9B en una RTX 3060 Ti. Si el PC de casa es ese, hoy rinde la mitad. No son pruebas iguales.
- Estimación con 29 ms de cálculo y 12 ms por salto: una gráfica, 34 tok/s; dos por internet, 19; cuatro, 13.

## Qué puede acercar el reparto a una sola gráfica

1. Varios tokens por viaje (borrador especulativo). En las pruebas con latencia simulada de `docs/design.md` dio de 1,3 a 2,1 veces más. **Con Qwen3.5-9B hoy no se usa.**
2. Cadenas cortas y de poca latencia.
3. Que coordine un PC con gráfica, no uno de solo CPU.
4. Menos espera en cada salto: medir antes cómo viajan los datos.

## Siguiente paso

- Herramienta propia que anote en un fichero, por respuesta y por nodo, cálculo y red, con este PC coordinando (`--local`). Los nodos de capas ya envían su tiempo de cálculo (`compute_micros`, `remote::Timing`), así que pueden seguir en una versión anterior.
- Hace falta **al menos un PC más con gráfica** para medir el reparto; con dos o tres se ve cómo crece la pérdida.
- Medir sin compilaciones de fondo y anotar modelo, nodos y latencias, como pide `AGENTS.md`.
