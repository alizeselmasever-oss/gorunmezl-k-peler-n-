"""
19_mont_gorunmezlik.py — Tam Gorunmezlik Pelerini
==================================================
Kameradaki TUMU VUCUDU (yuz, mont, eller, her sey)
arka planla degistirerek tamamen gorunmez yapar.

Yontem: Arka plan cikarma (Background Subtraction)
  - Kaydedilen arka plan ile canli kareyi karsilastirir
  - Farkli olan her piksel = insan (on plan)
  - On plan pikselleri arka planla degistirilir

Kontroller:
  BOSLUK  : Arka plani kaydet (kamera onunde KIMSE olmasin!)
  S       : Hassasiyet modu degistir (dusuk/orta/yuksek)
  Q / ESC : Cikis
"""

import cv2
import numpy as np

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[HATA] Kamera acilamadi!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    cv2.namedWindow("Tam Gorunmezlik")
    
    print("=" * 50)
    print("  TAM GORUNMEZLIK PELERINI")
    print("=" * 50)
    print()
    print("  Kameranin onunden CEKILIN,")
    print("  sadece arka plan gozuksun.")
    print("  Ardindan BOSLUK tusuna basin.")
    print()
    print("  BOSLUK : Arka plani kaydet")
    print("  S      : Hassasiyet degistir")
    print("  Q/ESC  : Cikis")
    print("=" * 50)
    
    background = None
    active = False
    
    # Hassasiyet seviyeleri (threshold)
    sensitivity_levels = [
        ("Dusuk", 40),      # Sadece cok belirgin farklar
        ("Orta", 25),       # Dengeli
        ("Yuksek", 15),     # Kucuk farklar bile yakalanir
    ]
    sensitivity_idx = 1  # Baslangic: Orta
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        display = frame.copy()
        
        if not active or background is None:
            # Arka plan bekleniyor
            cv2.putText(display, "Kameradan CEKILIN, BOSLUK'a basin",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display, "(Arka plan kaydedilecek - KIMSE olmasin!)",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            # -- Gorunmezlik efekti --
            sens_name, threshold = sensitivity_levels[sensitivity_idx]
            
            # 1. Arka plan ile anlık kareyi karsilastir
            # Her iki goruntuyu de bulaniklas (gurultuyu azalt)
            bg_blur = cv2.GaussianBlur(background, (21, 21), 0)
            fr_blur = cv2.GaussianBlur(frame, (21, 21), 0)
            
            # 2. Mutlak fark hesapla (her kanal icin)
            diff = cv2.absdiff(bg_blur, fr_blur)
            
            # 3. Gri tona cevir ve esikle
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray_diff, threshold, 255, cv2.THRESH_BINARY)
            
            # 4. Morfolojik islemler ile maskeyi temizle
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=4)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
            mask = cv2.dilate(mask, kernel, iterations=3)
            
            # 5. Maske kenarlarini yumusat (dogal gecis)
            mask = cv2.GaussianBlur(mask, (21, 21), 0)
            
            # 6. Maskeyi 0-1 araligina normalize et
            mask_norm = mask.astype(np.float32) / 255.0
            mask_3ch = np.stack([mask_norm] * 3, axis=2)
            inv_mask = 1.0 - mask_3ch
            
            # 7. Gorunmezlik: on plan -> arka plan ile degistir
            # Maskelenen bolge (insan) = arka plan
            # Geri kalan = anlik kare (olduqu gibi)
            display = (background.astype(np.float32) * mask_3ch +
                       frame.astype(np.float32) * inv_mask)
            display = display.astype(np.uint8)
            
            # Bilgi yazilari
            cv2.putText(display, "GORUNMEZLIK AKTIF!",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, f"Hassasiyet: {sens_name} (S ile degistir) | Q: Cikis",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
        cv2.imshow("Tam Gorunmezlik", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:
            break
            
        elif key == ord(' '):
            # Arka plan kaydet (30 kare ortalamasi)
            print("[...] Arka plan kaydediliyor...")
            bg_frames = []
            for _ in range(30):
                ret_bg, frame_bg = cap.read()
                if ret_bg:
                    bg_frames.append(cv2.flip(frame_bg, 1).astype(np.float32))
            background = np.mean(bg_frames, axis=0).astype(np.uint8)
            active = True
            print("[OK] Arka plan kaydedildi! Simdi kameranin onune gecin.")
            
        elif key == ord('s'):
            # Hassasiyet degistir
            sensitivity_idx = (sensitivity_idx + 1) % len(sensitivity_levels)
            name, val = sensitivity_levels[sensitivity_idx]
            print(f"[*] Hassasiyet: {name} (esik={val})")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
