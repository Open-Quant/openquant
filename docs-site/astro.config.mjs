import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { remarkBaseUrl } from './scripts/remark-base-url.mjs';
import { remarkApiReference } from './scripts/remark-api-reference.mjs';
import { monographDark, monographLight } from './src/styles/code-themes.mjs';
import { codeScrollLabels } from './scripts/expressive-code-accessibility.mjs';

export default defineConfig({
  site: 'https://open-quant.github.io',
  base: '/openquant',
  output: 'static',
  // Preserve Starlight's pre-0.43 selector specificity across the dependency bump.
  scopedStyleStrategy: 'where',
  markdown: {
    // Astro 7 defaults to the Sätteri Markdown processor, which does not run remark/rehype
    // plugins. These pages rely on remark-math/rehype-katex and the two local remark plugins,
    // so keep the unified (remark) processor and hand the plugins to it.
    processor: unified({
      // remarkApiReference must run before remarkBaseUrl: its links are base-relative.
      remarkPlugins: [remarkMath, remarkApiReference(), remarkBaseUrl({ base: '/openquant' })],
      rehypePlugins: [rehypeKatex],
    }),
  },
  integrations: [
    starlight({
      title: 'OpenQuant',
      description: 'Rust implementations of the methods in Advances in Financial Machine Learning, with Python bindings.',
      logo: {
        src: './src/assets/openquant-mark.svg',
        alt: 'OpenQuant',
      },
      head: [
        {
          tag: 'link',
          attrs: { rel: 'alternate', type: 'text/plain', title: 'OpenQuant agent index', href: '/openquant/llms.txt' },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'preconnect',
            href: 'https://fonts.googleapis.com',
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'preconnect',
            href: 'https://fonts.gstatic.com',
            crossorigin: true,
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'stylesheet',
            // Exactly the weights in docs/design/identity/tokens.md; no others may be requested.
            href: 'https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;600&display=swap',
          },
        },
      ],
      expressiveCode: {
        plugins: [codeScrollLabels()],
        themes: [monographDark, monographLight],
        styleOverrides: {
          borderRadius: '3px',
          borderColor: 'var(--oq-rule)',
          codeFontFamily: 'var(--oq-mono)',
          codeFontSize: '0.86rem',
          codeLineHeight: '1.6',
          uiFontFamily: 'var(--oq-sans)',
          frames: {
            frameBoxShadowCssValue: 'none',
            terminalBackground: 'var(--oq-surface)',
            terminalTitlebarBackground: 'var(--oq-surface)',
            terminalTitlebarBorderBottomColor: 'var(--oq-rule)',
            terminalTitlebarDotsForeground: 'var(--oq-muted)',
            editorBackground: 'var(--oq-surface)',
            editorTabBarBackground: 'var(--oq-surface)',
            editorTabBarBorderBottomColor: 'var(--oq-rule)',
            editorActiveTabBackground: 'var(--oq-surface)',
            editorActiveTabIndicatorTopColor: 'var(--oq-accent)',
          },
        },
      },
      customCss: [
        'katex/dist/katex.min.css',
        './src/styles/starlight.css',
      ],
      components: {
        // Derives each page's status pill from its `status` frontmatter rather
        // than from hand-written markup in `banner.content`.
        Banner: './src/components/DocStatusBanner.astro',
        Hero: './src/components/ResearchHero.astro',
        Sidebar: './src/components/CollapsedSidebar.astro',
      },
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/Open-Quant/openquant' },
      ],
      // Seven top-level groups. It was twenty, thirteen of them one AFML
      // chapter each and five holding a single page, so a reader scrolled past
      // a chapter menu to reach Reference, Governance and Coverage. The AFML
      // chapters are still here — nested one level inside Modules, where a
      // one-page chapter costs a line rather than a heading.
      sidebar: [
        {
          label: 'Getting Started',
          collapsed: true,
          items: [
            { label: 'Overview', link: '/' },
            { label: 'For humans: Quickstart', link: '/quickstart/' },
            { label: 'For agents', link: '/agents/' },
          ],
        },
        {
          label: 'Setup',
          collapsed: true,
          items: [{ autogenerate: { directory: 'setup' } }],
        },
        {
          label: 'Workflows',
          collapsed: true,
          items: [{ autogenerate: { directory: 'workflows' } }],
        },
        {
          // The research gallery (runbooks/index.md, generated from the executed
          // notebooks by scripts/docs/generate_site_pages.py) and one page per runbook.
          label: 'Research',
          collapsed: true,
          items: [{ autogenerate: { directory: 'runbooks' } }],
        },
        {
          label: 'Modules',
          collapsed: true,
          items: [
            { label: 'All Modules', link: '/modules/' },
            {
              label: 'Ch 2: Data Structures',
              collapsed: true,
              items: [
                { slug: 'modules/data-structures' },
                { slug: 'modules/filters' },
                { slug: 'modules/etf-trick' },
              ],
            },
            {
              label: 'Ch 3: Labeling',
              collapsed: true,
              items: [
                { slug: 'modules/labeling' },
              ],
            },
            {
              label: 'Ch 4: Sample Weights',
              collapsed: true,
              items: [
                { slug: 'modules/sampling' },
                { slug: 'modules/sample-weights' },
                { slug: 'modules/sb-bagging' },
              ],
            },
            {
              label: 'Ch 5–7: Features & Validation',
              collapsed: true,
              items: [
                { slug: 'modules/fracdiff' },
                { slug: 'modules/ensemble-methods' },
                { slug: 'modules/cross-validation' },
              ],
            },
            {
              label: 'Ch 8–9: Importance & Tuning',
              collapsed: true,
              items: [
                { slug: 'modules/feature-importance' },
                { slug: 'modules/fingerprint' },
                { slug: 'modules/hyperparameter-tuning' },
              ],
            },
            {
              label: 'Ch 10–13: Bet Sizing & Backtesting',
              collapsed: true,
              items: [
                { slug: 'modules/bet-sizing' },
                { slug: 'modules/backtesting-engine' },
                { slug: 'modules/synthetic-backtesting' },
              ],
            },
            {
              label: 'Ch 14–15: Diagnostics & Risk',
              collapsed: true,
              items: [
                { slug: 'modules/backtest-statistics' },
                { slug: 'modules/risk-metrics' },
                { slug: 'modules/strategy-risk' },
              ],
            },
            {
              label: 'Ch 16: Portfolio Construction',
              collapsed: true,
              items: [
                { slug: 'modules/hrp' },
                { slug: 'modules/hcaa' },
                { slug: 'modules/onc' },
                { slug: 'modules/cla' },
                { slug: 'modules/portfolio-optimization' },
              ],
            },
            {
              label: 'Ch 17–19: Microstructure & Regimes',
              collapsed: true,
              items: [
                { slug: 'modules/structural-breaks' },
                { slug: 'modules/microstructural-features' },
                { slug: 'modules/codependence' },
              ],
            },
            {
              label: 'Ch 20–22: HPC & Advanced',
              collapsed: true,
              items: [
                { slug: 'modules/hpc-parallel' },
                { slug: 'modules/combinatorial-optimization' },
                { slug: 'modules/dynamic-allocation' },
                { slug: 'modules/streaming-hpc' },
              ],
            },
            {
              label: 'Shared Utilities',
              collapsed: true,
              items: [
                { slug: 'modules/ef3m' },
                { slug: 'modules/util-fast-ewma' },
                { slug: 'modules/util-volatility' },
              ],
            },
            {
              label: 'Point-in-time Inputs',
              collapsed: true,
              items: [
                { slug: 'modules/provenance' },
                { slug: 'modules/feature-assembly' },
                { slug: 'modules/availability' },
              ],
            },
            {
              label: 'Python Modules',
              collapsed: true,
              items: [
                { slug: 'modules/data' },
                { slug: 'modules/data-processing' },
                { slug: 'modules/evaluation' },
                { slug: 'modules/feature-diagnostics' },
                { slug: 'modules/pipeline' },
                { slug: 'modules/research' },
                { slug: 'modules/adapters' },
                { slug: 'modules/viz' },
              ],
            },
          ],
        },
        {
          label: 'Reference',
          collapsed: true,
          items: [
            { slug: 'module-reference/api-task-guide' },
            { slug: 'module-reference/by-afml-chapter' },
            { slug: 'examples/catalog' },
            // Generated: from the built extension (scripts/generate_python_api_reference.py)
            // and from `cargo doc`, staged into dist/api/rust/ by scripts/stage-rustdoc.mjs.
            { label: 'Python API', link: '/api/python/' },
            { label: 'Rust API (rustdoc)', link: '/api/rust/openquant/' },
          ],
        },
        {
          // Governance, and the performance and changelog pages generated from
          // benchmarks/ and CHANGELOG.md. The five governance stubs were folded into
          // project/governance.md.
          label: 'Project',
          collapsed: true,
          items: [
            { slug: 'project/governance' },
            { slug: 'project/performance' },
            { slug: 'project/changelog' },
            { label: 'Coverage', link: '/coverage/' },
          ],
        },
      ],
    }),
  ],
  redirects: {
    '/getting-started': '/openquant/setup/local-build/',
    '/guides': '/openquant/workflows/rust-core-workflow/',
    '/tutorials': '/openquant/workflows/python-core-workflow/',
    '/notebook-research-workflow': '/openquant/workflows/notebook-research-workflow/',
    // api-surfaces.md was merged into the module index as 'By language surface'.
    '/api-reference': '/openquant/modules/',
    '/examples': '/openquant/examples/catalog/',
    // '/modules' intentionally absent: it shadowed the real modules/index.md page
    // and broke the homepage "Browse Modules" CTA.
    // indexing-and-discovery.md described the sidebar; its discovery paths now
    // live on the home page.
    '/search': '/openquant/',
    '/publishing': '/openquant/project/governance/#versioning-and-releases',
    '/performance': '/openquant/project/performance/',
    '/contributing': '/openquant/project/governance/#support-and-escalation',
    '/faq': '/openquant/project/governance/#methodology-and-leakage-controls',
    '/research': '/openquant/runbooks/',
    '/changelog': '/openquant/project/changelog/',
    // The five governance pages were folded into one.
    '/governance/methodology-and-leakage-controls':
      '/openquant/project/governance/#methodology-and-leakage-controls',
    '/governance/reproducibility-and-artifact-contracts':
      '/openquant/project/governance/#reproducibility',
    '/governance/benchmark-policy': '/openquant/project/performance/',
    '/governance/versioning-and-release-policy':
      '/openquant/project/governance/#versioning-and-releases',
    '/governance/support-and-escalation': '/openquant/project/governance/#support-and-escalation',
    '/module': '/openquant/modules/',
  },
});
