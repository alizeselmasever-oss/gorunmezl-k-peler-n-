"""
22_mont_kahverengi_hacim.py
=========================================================
Kahverengi montunuzun ekranda kapladigi hacmi (alani) hesaplar,
Gauss filtresi ile gurultuleri engeller ve gorunmezlik uygular.

Adimlar:
  1. BOSLUK : Arka plani kaydet
  2. FARE   : Kahverengi montunuza tiklayin (renk secimi)
  3. Ekranda "Kahverengi Alan (Hacim)" hesaplamasi gozukur 
     ve mont gorunmez olur.

Kontroller:
  BOSLUK  : Arka plani yeniden kaydet
  R       : Renk secimini sifirla
  +/-     : Toleransi ayarla
  Q / ESC : Cikis
"""

import cv2
import numpy as np

selected_color_hsv = None
color_selected = False
hsv_frame = None

def mouse_callback(event, x, y, flags, param):
    global selected_color_hsv, color_selected, hsv_frame
    if event == cv2.EVENT_LBUTTONDOWN and hsv_frame is not None:
        h, w = hsv_frame.shape[:2]
        x1, y1 = max(0, x-5), max(0, y-5)
        x2, y2 = min(w, x+6), min(h, y+6)
        roi = hsv_frame[y1:y2, x1:x2]
        selected_color_hsv = np.mean(roi, axis=(0, 1)).astype(int)
        color_selected = True
        print(f"[RENK SECILDI] Kahverengi (veya secilen renk) HSV: {selected_color_hsv}")

def create_mask(hsv, target_hsv, h_range=15, s_range=50, v_range=50):
    """Secilen renge gore maske uretir."""
    th, ts, tv = target_hsv
    lower = np.array([max(0, th-h_range), max(0, ts-s_range), max(0, tv-v_range)])
    upper = np.array([min(179, th+h_range), min(255, ts+s_range), min(255, tv+v_range)])
    
    mask = cv2.inRange(hsv, lower, upper)
    
    # Morfolojik islemlerle kalan ufak puruzleri kapat
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Maske uzerinde Gaussian Blur
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    
    return mask

def main():
    global hsv_frame, selected_color_hsv, color_selected
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[HATA] Kamera acilamadi!")
        return
        
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    win_name = "Kahverengi Mont Hacim & Gorunmezlik"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, mouse_callback)
    
    background = None
    state = "WAITING_BG"
    h_range = 15
    
    print("==================================================")
    print(" KAHVERENGI HACIM HESAPLAMA & GAUSS GORUNMEZLIK")
    print("==================================================")
    print(" 1. Kameradan cekilip BOSLUK tusuna basin.")
    print(" 2. Montu giyip kameraya gosterin ve tiklayin.")
    print("==================================================")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        total_pixels = frame.shape[0] * frame.shape[1]
        
        # ---------------------------------------------------------
        # 1. GURULTU ENGELLEME: Ana Goruntuye Gaussian Blur Uygula
        # ---------------------------------------------------------
        # Kamera sensorundeki kucuk noktalanmalari ve isik oynamalarini
        # engellemek icin goruntuyu isleme sokmadan once Gauss uygulariz.
        frame_blurred = cv2.GaussianBlur(frame, (9, 9), 0)
        
        # Blur edilmis goruntu uzerinden HSV'ye geciyoruz (daha kararli maske icin)
        hsv_frame = cv2.cvtColor(frame_blurred, cv2.COLOR_BGR2HSV)
        display = frame.copy()
        
        if state == "WAITING_BG":
            cv2.putText(display, "ADIM 1: Arka Plani Kaydet (BOSLUK)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        
        elif state == "WAITING_COLOR":
            cv2.putText(display, "ADIM 2: Montunuza TIKLAYIN", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if color_selected:
                state = "ACTIVE"
                
        elif state == "ACTIVE":
            # Maske Olustur
            mask = create_mask(hsv_frame, selected_color_hsv, h_range=h_range)
            
            # ---------------------------------------------------------
            # 2. HACIM (ALAN) HESAPLAMA
            # ---------------------------------------------------------
            # Maskede beyaza (255'e yakin) boyanmis pikselleri sayariz
            # (Gaussian blur kullandigimiz icin esik degerinden buyuk olanlari sayiyoruz)
            brown_pixels = cv2.countNonZero((mask > 127).astype(np.uint8))
            volume_percentage = (brown_pixels / total_pixels) * 100
            
            # Gorunmezlik islemi
            mask_norm = mask.astype(np.float32) / 255.0
            mask_3ch = np.stack([mask_norm]*3, axis=2)
            inv_mask = 1.0 - mask_3ch
            
            display = (background.astype(np.float32) * mask_3ch +
                       frame.astype(np.float32) * inv_mask).astype(np.uint8)
            
            # Ekrana Yazdir
            cv2.putText(display, "GAUSS GORUNMEZLIK AKTIF", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Hacim Metni (Buyuk ve Vurgulu)
            vol_text = f"MONT HACMI: %{volume_percentage:.1f} ({brown_pixels} piksel)"
            cv2.putText(display, vol_text, (20, 70),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 150, 255), 2)
            
            cv2.putText(display, f"Hassasiyet (+/-): {h_range}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(win_name, display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord(' '):
            print("[...] Arka plan kaydediliyor...")
            bg_frames = []
            for _ in range(30):
                ret_bg, frame_bg = cap.read()
                if ret_bg:
                    bg_frames.append(cv2.flip(frame_bg, 1).astype(np.float32))
            background = np.mean(bg_frames, axis=0).astype(np.uint8)
            state = "WAITING_COLOR"
            color_selected = False
            selected_color_hsv = None
            print("[OK] Arka plan kaydedildi! Montunuza tiklayin.")
        elif key == ord('r'):
            color_selected = False
            state = "WAITING_COLOR"
        elif key == ord('+') or key == ord('='):
            h_range = min(h_range + 2, 50)
        elif key == ord('-'):
            h_range = max(h_range - 2, 5)
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
