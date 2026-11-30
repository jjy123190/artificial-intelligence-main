import type { LiveCatalog } from "./product-contract";

export function MethodGuide({ snapshot }: { snapshot: LiveCatalog }) {
  return (
    <section
      className="rp-section method-guide"
      aria-label="小样本方法与校准原理"
    >
      <h2>从少量标注到新类别识别</h2>
      <p className="rp-lead">
        医疗影像、工业缺陷和小众物种的标注依赖专业知识。本实验以这些场景为动机，在mini-ImageNet上验证小样本分类；每个新任务只提供每类1张或5张带标签的支持图像。
      </p>
      <div className="mg-path">
        <article>
          <span>01</span>
          <h3>迁移与度量学习</h3>
          <p>
            先在基础64类学习特征，再用支持样本建立类别原型。Baseline采用交叉熵训练的ResNet12与余弦最近原型。
          </p>
        </article>
        <article>
          <span>02</span>
          <h3>优化式元学习</h3>
          <p>
            MAML通过任务级训练学习易于适应的网络初始化。每个测试任务重新出发，仅用支持标签更新全网络。
          </p>
        </article>
        <article>
          <span>03</span>
          <h3>统计校准与转导推断</h3>
          <p>
            从基础类迁移统计先验，校准新类的均值和方差；利用同一任务的无标签查询特征自适应更新原型。
          </p>
        </article>
      </div>
      <details className="mg-details" open>
        <summary>CNN特征偏移与小样本过拟合</summary>
        <p>
          基础类与未见类在外观、背景和姿态上的差异，会使已有特征分布不再适合新任务。支持集很小时，样本均值容易偏离真实类别中心；1-shot无法独立估计类内方差。原型或网络可能过度依赖偶然纹理，导致泛化下降。
        </p>
        <p>
          训练类与未见类的偏移，应在同一冻结主干和同一归一化坐标下比较两组图片的均值、方差。网页的「本次特征校准诊断」比较的则是当前支持图与查询图；它不是训练到测试的偏移，也不能单独证明过拟合。各模块对本次分类的影响，请看同任务的配对消融。
        </p>
      </details>
      <details className="mg-details">
        <summary>训练目标：交叉熵＋分布对齐</summary>
        <div className="mg-formula">
          L = L<sub>CE</sub> + λ (MSE(μ<sub>a</sub>, μ<sub>b</sub>) + MSE(σ²
          <sub>a</sub>, σ²<sub>b</sub>))
        </div>
        <p>
          对同一训练批的两种增强视图比较归一化特征的批均值与逐维方差。CE分支λ=0，分布对齐分支λ=0.75。前8轮共享训练，之后复制相同权重和优化器状态，再各训练12轮；样本顺序、增强随机数与优化预算匹配。
        </p>
        <p>
          对齐只使用基础训练类图像。基础统计先验同样从训练类特征估计，验证集用于选校准规则，测试标签只用于预测后的评分。
        </p>
      </details>
      <details className="mg-details">
        <summary>均值、方差与原型如何校准</summary>
        <ol>
          <li>
            <strong>特征处理：</strong>
            对256维全局特征归一化，减去训练集特征中心，再次归一化。
          </li>
          <li>
            <strong>均值收缩：</strong>
            按支持原型选取3个相近基础类，将支持均值向其统计先验收缩，选定权重为0.10。
          </li>
          <li>
            <strong>方差收缩：</strong>
            以4个先验自由度融合支持样本方差和基础类逐维方差，再以0.20的混合权重形成距离尺度。
          </li>
          <li>
            <strong>原型更新：</strong>
            支持原型作锚，按无标签查询的软分配迭代更新8步。是否使用查询均衡作为独立开关。
          </li>
        </ol>
        <p>
          完整特征校准以单视图进行推断。均衡步骤约束软分配质量，最终仍逐张取最高分，不强制每个预测类别恰好15张；默认局部匹配模型则使用独立的区域核与多初值原型，均衡任务采用硬容量分配；普通上传关闭软均衡与硬容量约束。
        </p>
      </details>
      <details className="mg-details">
        <summary>MAML训练与任务适应</summary>
        <p>
          以监督训练的256维ResNet12初始化，额外执行6轮×64个元训练任务。内循环仅使用支持标签，外循环通过查询损失更新初始化，训练保留完整二阶梯度；测试只需要一阶梯度完成1步支持集适应，学习率0.06。
        </p>
        <p>
          各任务重新加载同一初始化，BatchNorm统计量冻结，卷积和归一化仿射参数仍参与适应。“MAML不进行任务适应”使用相同权重直接预测，用于检验适应步骤的作用。
        </p>
      </details>
      <details className="mg-details">
        <summary>方法优劣、局限与后续方向</summary>
        <p>
          Baseline流程简单、预测独立；MAML提供任务适应能力但需要额外元训练与梯度计算；完整校准能利用无标签查询改善原型，但效果依赖任务分布和推理设置。各模块的本次效果在实时消融表中查看；一次任务中正向或负向差值都不能证明稳定增益。
        </p>
        <p>
          各分支仅一条训练轨迹，当前展示为单次任务实测；MAML与监督分支训练预算不同，公开测试任务也并非全新盲测。后续应验证多训练种子、更充分的MAML预算、不均衡任务、跨域图像与独立保留集。
        </p>
      </details>
      <details className="mg-details">
        <summary>Windows本地终端部署</summary>
        <p>
          FastAPI加载本地权重、基础类统计与测试图片，PyTorch在CPU完成图像编码、分类和任务适应，React显示结果，预测过程不调用云端模型。
        </p>
        <dl className="rp-specs">
          <div>
            <dt>骨干与输入</dt>
            <dd>4个残差块，每块3层3×3卷积；256维输出，84×84 RGB图像</dd>
          </div>
          <div>
            <dt>参数规模</dt>
            <dd>
              Baseline与校准含64类训练头 2,018,048；MAML含5类头
              2,002,885；默认局部匹配含空间头
              {snapshot.model.parameters.toLocaleString()}
            </dd>
          </div>
          <div>
            <dt>计时范围</dt>
            <dd>
              页面显示本次图像编码与分类耗时，不含首次加载、网络传输及渲染
            </dd>
          </div>
          <div>
            <dt>实测平台范围</dt>
            <dd>Windows本机CPU；未将结果表述为手机、ARM或NPU实测</dd>
          </div>
        </dl>
        <p>
          256维指特征向量的长度，不是模型参数量。实际运行开销可在分类结果中查看。准确率来自mini-ImageNet任务，不代表已验证医疗、工业或物种业务效果。
        </p>
      </details>
    </section>
  );
}
