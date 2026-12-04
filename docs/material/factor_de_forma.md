# Factor de forma (material de la cátedra)

Fp = Área / Perímetro²

Para un círculo:

```
A  = π·r²
P  = 2·π·r
Fp = A / P² = (π·r²) / (4·π²·r²) = 1 / (4·π) = 0.0796
1/Fp = 12.57
```

Por eso se usa el factor normalizado ρ = 4·π·Área / Perímetro², que vale 1 para un círculo.

| Medida | Función de OpenCV |
|---|---|
| Contorno | `cv2.findContours()` → `cnt` |
| Área | `cv2.contourArea(cnt)` |
| Perímetro | `cv2.arcLength(cnt, True)` |
