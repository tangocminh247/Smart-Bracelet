import os
import time
import numpy as np
import sounddevice as sd
import RPi.GPIO as GPIO
from RPLCD.i2c import CharLCD

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    from ai_edge_litert import interpreter as tflite

# ==================== 1. CAU HINH MAN HINH LCD I2C ====================
# Doi 0x27 thanh 0x3f neu lenh i2cdetect -y 1 hien ra 3f
LCD_ADDRESS = 0x21
try:
    lcd = CharLCD(i2c_expander='PCF8574', address=LCD_ADDRESS, port=1, cols=16, rows=2)
    lcd.clear()
    lcd.write_string("KHOI DONG AI...")
    has_lcd = True
except Exception as e:
    print("Khong tim thay LCD I2C:", e)
    has_lcd = False

def lcd_show(line1, line2=""):
    """Hien thi 2 dong chu len man hinh LCD 16x2"""
    if not has_lcd:
        return
    try:
        lcd.clear()
        lcd.cursor_pos = (0, 0)
        lcd.write_string(line1[:16])
        if line2:
            lcd.cursor_pos = (1, 0)
            lcd.write_string(line2[:16])
    except Exception:
        pass

# ==================== 2. CAU HINH CHAN SERVO (GPIO 19) ====================
SERVO_PIN = 19

GPIO.setmode(GPIO.BCM)
GPIO.setup(SERVO_PIN, GPIO.OUT)

pwm = GPIO.PWM(SERVO_PIN, 50)
pwm.start(0)

def servo_vibrate(mode="NORMAL"):
    """Tang bien do goc va thoi gian lay da de tao cu giat rung manh"""
    if mode == "URGENT":
        # Coi uu tien (Siren): Vang goc cuc rong (20 - 160 do), 8 nhip manh
        for _ in range(8):
            pwm.ChangeDutyCycle(3.5)   # Goc ~20 do
            time.sleep(0.10)
            pwm.ChangeDutyCycle(11.5)  # Goc ~160 do
            time.sleep(0.10)
    else:
        # Coi xe thuong (Car Horn): Vang goc rong (35 - 145 do), 4 nhip
        for _ in range(6):
            pwm.ChangeDutyCycle(5)   # Goc ~36 do
            time.sleep(0.09)
            pwm.ChangeDutyCycle(10.5)  # Goc ~144 do
            time.sleep(0.09)

    # Dua ve giua (90 do) va ngat xung
    pwm.ChangeDutyCycle(7.5)
    time.sleep(0.12)
    pwm.ChangeDutyCycle(0)

# ==================== 3. TAI MO HINH AI (.TFLITE) ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YAMNET_SAMPLES = 15600
MIC_RATE = 48000
RATIO = MIC_RATE // 16000
MIC_SAMPLES = YAMNET_SAMPLES * RATIO

yamnet_interpreter = tflite.Interpreter(model_path=os.path.join(BASE_DIR, "yamnet.tflite"))
yamnet_in = yamnet_interpreter.get_input_details()
yamnet_interpreter.resize_tensor_input(yamnet_in[0]['index'], [YAMNET_SAMPLES])
yamnet_interpreter.allocate_tensors()
yamnet_out = yamnet_interpreter.get_output_details()

clf_interpreter = tflite.Interpreter(model_path=os.path.join(BASE_DIR, "classifier.tflite"))
clf_interpreter.allocate_tensors()
clf_in = clf_interpreter.get_input_details()
clf_out = clf_interpreter.get_output_details()

with open(os.path.join(BASE_DIR, "labels.txt"), "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f.readlines()]

RMS_THRESHOLD = 0.03
CONFIDENCE_THRESHOLD = 0.80

# ==================== 4. VONG LAP LANG NGHE & CANH BAO ====================
sd.default.device = 1
print("Micro dang dung:", sd.query_devices(kind='input')['name'])
print("=== HE THONG VONG RUNG AI DA SAN SANG (Nhan Ctrl + C de dung) ===\n")
lcd_show("HE THONG SAN SANG", "Dang lang nghe..")

try:
    while True:
        audio = sd.rec(MIC_SAMPLES, samplerate=MIC_RATE, channels=1, dtype='float32')
        sd.wait()
        wav = audio.flatten()[::RATIO]

        # 1. Kiem tra do lon am thanh
        rms_vol = np.sqrt(np.mean(wav**2))
        if rms_vol < RMS_THRESHOLD:
            print(f"[Yen tinh - RMS: {rms_vol:.4f}] -> Khong rung")
            lcd_show("TRANG THAI: YEN", f"Am luong: {rms_vol:.3f}")
            continue

        # 2. Trich xuat dac trung qua YAMNet
        yamnet_interpreter.set_tensor(yamnet_in[0]['index'], wav)
        yamnet_interpreter.invoke()
        embeddings = yamnet_interpreter.get_tensor(yamnet_out[1]['index'])
        mean_emb = np.mean(embeddings, axis=0, keepdims=True).astype(np.float32)

        # 3. Phan loai am thanh
        clf_interpreter.set_tensor(clf_in[0]['index'], mean_emb)
        clf_interpreter.invoke()
        preds = clf_interpreter.get_tensor(clf_out[0]['index'])[0]

        top_idx = np.argmax(preds)
        top_label = labels[top_idx]
        confidence = preds[top_idx]

        # 4. Hien thi len LCD va kich hoat Servo rung
        if top_label != "Noise" and confidence >= CONFIDENCE_THRESHOLD:
            print(f"[CANH BAO RUNG!] {top_label} ({confidence*100:.1f}%) | RMS: {rms_vol:.3f}")
            if top_label == "Siren":
                lcd_show("! COI UU TIEN !", f"Tin cay: {confidence*100:.0f}%")
                servo_vibrate("URGENT")
            else:
                lcd_show("! CANH BAO COI !", f"{top_label}: {confidence*100:.0f}%")
                servo_vibrate("NORMAL")
        else:
            print(f"[An toan] ({top_label}: {confidence*100:.1f}%) | RMS: {rms_vol:.3f}")
            lcd_show("AN TOAN", f"{top_label}: {confidence*100:.0f}%")

except KeyboardInterrupt:
    print("\nDa dung he thong.")
    lcd_show("DA DUNG HE THONG", "")
finally:
    pwm.stop()
    GPIO.cleanup()