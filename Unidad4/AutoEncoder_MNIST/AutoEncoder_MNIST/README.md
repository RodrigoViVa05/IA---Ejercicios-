# Autoencoder convolucional con dígitos escritos a mano (MNIST)

Materia: Fundamentos de Inteligencia Artificial
Alumno: Rodrigo Villegas Valdez
No. de control: 23170371

## ¿De qué trata?

Hice un **autoencoder convolucional** con PyTorch. Un autoencoder es una red que aprende a reconstruir su propia entrada:
el encoder comprime la imagen en un vector pequeño (el espacio latente) y el decoder la vuelve a armar a partir de ese
vector. Aquí comprimo dígitos escritos a mano de **784 píxeles a solo 16 números** y reviso qué tan bien se reconstruyen.

Además de entrenar la red, hice tres cosas extra: compararla contra PCA, visualizar el espacio latente en 2D y interpolar
entre dos dígitos dentro del espacio latente.

## Archivos de esta carpeta

| Archivo | Para qué sirve |
|---|---|
| `autoencoder_mnist.ipynb` | Cuaderno con todo el trabajo: datos, modelo, entrenamiento, resultados y guardado |
| `requirements.txt` | Librerías que se necesitan |

## Dataset

**MNIST**: 70,000 imágenes de dígitos (0 al 9) en escala de grises de 28 × 28 píxeles. Trae 60,000 para entrenar y
10,000 para probar. Del conjunto de entrenamiento aparté el 15 % para validación. El cuaderno lo descarga solo con
`torchvision`, no hay que subir archivos ni conectar Google Drive.

## El modelo

| Parte | Capa | Salida |
|---|---|---|
| Encoder | Conv2d (16 filtros, stride 2) + ReLU | 16 × 14 × 14 |
| Encoder | Conv2d (32 filtros, stride 2) + ReLU | 32 × 7 × 7 |
| Encoder | Conv2d (64 filtros, stride 1) + ReLU | 64 × 7 × 7 |
| Encoder | Flatten + Linear | vector latente de 16 números |
| Decoder | Linear + ReLU + Unflatten | 64 × 7 × 7 |
| Decoder | ConvTranspose2d (32 filtros, stride 2) + ReLU | 32 × 14 × 14 |
| Decoder | ConvTranspose2d (16 filtros, stride 2) + ReLU | 16 × 28 × 28 |
| Decoder | Conv2d (1 filtro) + Sigmoid | 1 × 28 × 28 |

## Cómo se entrena

- Pérdida: **MSE** entre la imagen reconstruida y la imagen original.
- Optimizador Adam con learning rate de 0.002, lotes de 256 y 15 épocas.
- No se usan las etiquetas para entrenar, por eso es aprendizaje no supervisado (las etiquetas solo sirven para
  colorear gráficas y calcular el error por dígito).

## Qué muestra el cuaderno

1. Un ejemplo de cada dígito del dataset.
2. Curva de pérdida de entrenamiento y validación.
3. **Comparación contra PCA** con 16 componentes, usando MSE y PSNR (en decibeles, más alto es mejor).
4. Comparación visual: original, vector latente (16 barras), reconstrucción del autoencoder y reconstrucción con PCA.
5. El espacio latente proyectado a 2D y coloreado por dígito.
6. **Interpolación** entre pares de dígitos (3 a 8, 1 a 7, 4 a 9, 0 a 6) en el espacio latente.
7. El error de reconstrucción de cada dígito, para ver cuál es el más fácil y cuál el más difícil.
8. Guardado de los pesos en `autoencoder_mnist.pth` y comprobación de que al cargarlos se obtiene la misma salida.
9. Un resumen con los números de la ejecución y mis conclusiones.

## Cómo ejecutarlo

En Google Colab: se sube el cuaderno (Archivo > Subir cuaderno) y se ejecuta todo (Entorno de ejecución > Ejecutar
todo). Con GPU tarda unos minutos y con CPU un poco más. No hay que instalar nada.

En la computadora:

```bash
pip install -r requirements.txt
jupyter notebook autoencoder_mnist.ipynb
```

## Cosas que noté

- Con 16 números el autoencoder llegó a un PSNR de 21.11 dB en prueba (MSE 0.00774), contra 15.71 dB de PCA con el mismo tamaño de vector: redujo el error un 71.2 %.
- Las curvas de entrenamiento y validación bajaron juntas, sin señales de sobreajuste.
- Sin usar etiquetas, el espacio latente agrupó el 1 y el 0 por separado, y mezcló 4, 7 y 9 por su parecido.
- Las interpolaciones producen dígitos razonables, pero en algunos pares (1→7, 4→9) el cambio es brusco a la mitad.
- El 8 fue el dígito más difícil de reconstruir y el 1 el más fácil.
- Mi primer modelo (ReLU, learning rate 0.002) colapsó y devolvía imágenes negras; lo arreglé con BatchNorm, LeakyReLU y learning rate de 0.001.
