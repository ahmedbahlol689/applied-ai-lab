# مشروع تصنيف الأرقام المرسومة محليًا

ده مشروع بسيط وكامل لمادة التعلم العميق، ومناسب جدًا لمحتوى المنهج الموجود في ملف المادة.

الفكرة: المستخدم يرسم رقم من 0 إلى 9 في صفحة ويب محلية، والموديل يتوقع الرقم ويعرض احتمالات كل فئة.

## ليه المشروع مناسب؟

- شغال محليًا بالكامل بدون API.
- فيه تدريب حقيقي لشبكة عصبية.
- فيه تجهيز بيانات و Augmentation.
- فيه تقييم للموديل.
- فيه نشر محلي كـ Web App.
- سهل شرحه في العرض والمناقشة.

## مكونات المشروع

- Dataset مولد محليًا من خطوط الجهاز باستخدام Python و Pillow.
- Neural Network مبنية بـ NumPy:
  - Input: صورة 28x28
  - Hidden Layer: ReLU
  - Output: Softmax لعشر أرقام
- Training باستخدام Backpropagation و Mini-batch Gradient Descent.
- Web App محلي فيه Canvas للرسم.
- Local Python server للتنبؤ.

## التشغيل

ثبت المتطلبات:

```bash
python -m pip install -r requirements.txt
```

درّب الموديل:

```bash
python src/train.py
```

شغل التطبيق:

```bash
python app.py
```

افتح:

```text
http://localhost:8000
```

## نقطة مهمة في التقرير

المشروع لا يستخدم موديل جاهز ولا خدمة خارجية. التدريب والتنبؤ والواجهة كلها على الجهاز، وده مناسب لفكرة "Local Deep Learning Application".
