# Abrir HTML y SVG del modelo: prueba en navegadores (24-12-2026)

Paso 5 de la tarea B4. El HTML puede venir de un nodo ajeno, así que al abrirlo no debe salir ninguna petición.

**Cómo se probó:** Chrome, Edge y Firefox sin ventana, con un perfil temporal, contra un servidor HTTP y un puerto UDP del propio PC que apuntan todo lo que llega. La página envuelta se compuso con la misma política y el mismo marco que `src/preview.rs`. Cada caso se abrió también sin envolver, para comprobar que la prueba detecta las peticiones.

## Resultado

| Caso | Con scripts permitidos (diseño inicial) | Sin scripts (lo que queda) |
|---|---|---|
| Imágenes, estilos, marcos, vídeo, precarga | nada | nada |
| `fetch`, `XMLHttpRequest`, WebSocket, `sendBeacon`, workers, `window.open` | nada | nada |
| Formulario, `location`, `top.location`, `meta refresh` | nada | nada |
| Contenido que intenta cerrar el marco | nada | nada |
| **WebRTC** | **sale tráfico en Chrome y Edge** | nada |

## Decisión

La página se enseña **sin ejecutar sus scripts** (`sandbox` vacío y sin `script-src`).

- La directiva `webrtc 'block'` no lo impidió en Chrome.
- Borrar `RTCPeerConnection` antes de cargar el contenido se salta con un marco `srcdoc` dentro de la página, en Chrome y en Edge.

**Lo que se pierde:** las páginas interactivas se ven, pero no funcionan. Queda a decisión del usuario si acepta esa fuga (la dirección IP y lo que se escriba en la página) a cambio de que funcionen.

## Límites de la prueba

- Algunos controles no detectaron nada, así que en esos casos el «nada» no demuestra tanto: carga de recursos en Chrome, y `top.location` y WebRTC en Firefox.
- No cubre las consultas DNS (`dns-prefetch`).
- Es una copia de la envoltura, no el botón «Abrir» de la app.
