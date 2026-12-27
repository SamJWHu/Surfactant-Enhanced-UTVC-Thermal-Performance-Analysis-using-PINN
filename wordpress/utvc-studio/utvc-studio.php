<?php
/**
 * Plugin Name: UTVC Studio
 * Description: 使用 [utvc_studio] 比較兩組均溫板研究設計。在瀏覽器以有限體積響應表試算，並另提供參數化物理約束網路研究推論及早期 PINN 歷史記錄。
 * Version: 0.3.0
 * Requires at least: 6.4
 * Requires PHP: 8.0
 * Text Domain: utvc-studio
 */

defined( 'ABSPATH' ) || exit;

final class UTVC_Studio_Embed {
    const VERSION = '0.3.0';

    public static function register() {
        if ( ! shortcode_exists( 'utvc_studio' ) ) {
            add_shortcode( 'utvc_studio', array( __CLASS__, 'render' ) );
        }
    }

    public static function render() {
        $file = plugins_url( 'assets/studio.html', __FILE__ );
        $url  = esc_url( add_query_arg( 'v', self::VERSION, $file ) );

        if ( is_feed() ) {
            return '<a href="' . $url . '">UTVC Studio</a>';
        }

        // No stylesheet, script or model payload is enqueued on unrelated pages.
        wp_enqueue_script(
            'utvc-studio-frame',
            plugins_url( 'assets/frame.js', __FILE__ ),
            array(),
            self::VERSION,
            true
        );

        return sprintf(
            '<section class="utvc-studio-embed alignwide" aria-label="UTVC Studio">'
            . '<p><a href="%1$s" target="_blank" rel="noopener noreferrer">在新分頁開啟工作台</a> · '
            . '<a href="%1$s" download="UTVC_Studio_0.3.0.html">下載離線工作台</a></p>'
            . '<iframe class="utvc-studio-frame" title="UTVC Studio 雙熱源均溫板研究試算" src="%1$s" '
            . 'sandbox="allow-scripts allow-downloads allow-modals allow-popups allow-popups-to-escape-sandbox" '
            . 'referrerpolicy="no-referrer" loading="lazy" height="1450" '
            . 'style="display:block;width:100%%;max-width:100%%;border:0"></iframe></section>',
            $url
        );
    }
}

add_action( 'init', array( 'UTVC_Studio_Embed', 'register' ) );
